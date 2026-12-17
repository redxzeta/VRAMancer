package model

import (
	"fmt"
	"os"
	"strings"

	"github.com/redxzeta/VRAMancer/internal/gguf"
)

// Estimate is a pre-measurement VRAM prediction with its breakdown, so
// `vramancer models --explain` and error messages can show where the number
// comes from.
type Estimate struct {
	TotalMB       int
	WeightsMB     int // tensors that live in VRAM (embedding tables excluded)
	EmbedMB       int // token / per-layer embeddings kept in host memory
	HostWeightsMB int // weights kept on the CPU by -ngl / --cpu-moe
	KVMB          int
	MMProjMB      int
	OverheadMB    int // CUDA context + compute/logit buffers
	Method        string
	Notes         []string
}

// Prepare estimates all variants before the event loop starts. Share parsed
// headers for the same file, then discard them once estimates are frozen.
func Prepare(specs map[string]*Spec) error {
	headers := map[string]*gguf.File{}
	for _, sp := range specs {
		if sp.RuntimeType == "simulation" {
			if sp.SimulatedVRAMMB <= 0 {
				return fmt.Errorf("model %s: unknown simulated VRAM size", sp.ID)
			}
			sp.estimateMB = sp.SimulatedVRAMMB
			continue
		}
		f := headers[sp.Path]
		if f == nil {
			var err error
			f, err = gguf.Read(sp.Path)
			if err != nil {
				return fmt.Errorf("model %s: %w", sp.ID, err)
			}
			headers[sp.Path] = f
		}
		e, err := estimateFromGGUF(sp, f)
		if err != nil {
			return fmt.Errorf("model %s: %w", sp.ID, err)
		}
		if !sp.Unchanged() {
			return fmt.Errorf("model %s: missing or changed launch files", sp.ID)
		}
		sp.estimateMB = e.TotalMB
	}
	return nil
}

func EstimateVRAM(sp *Spec) Estimate {
	if sp.RuntimeType == "simulation" {
		return Estimate{TotalMB: sp.SimulatedVRAMMB, Method: "simulation"}
	}
	f, err := gguf.Read(sp.Path)
	if err == nil {
		var est Estimate
		est, err = estimateFromGGUF(sp, f)
		if err == nil {
			return est
		}
	}
	return Estimate{Method: "unknown", Notes: []string{err.Error()}}
}

const (
	mb            = 1024 * 1024
	cudaContextMB = 128 // driver context per process
	nUbatch       = 512 // llama-server default; logits buffer is n_ubatch x vocab x f32
	swaPad        = 512 // llama.cpp pads the SWA cache by about n_ubatch tokens
	mmprojBufMB   = 256 // vision/audio encoder compute buffers
)

func mib(n uint64) int { return int((n + mb - 1) / mb) }

func estimateFromGGUF(sp *Spec, f *gguf.File) (Estimate, error) {
	if kind, ok := f.KV["general.type"]; ok && kind != "model" {
		return Estimate{}, fmt.Errorf("expected a model GGUF, unsupported general.type")
	}
	if f.Arch() == "" || len(f.Tensors) == 0 || sp.Ctx <= 0 || sp.Parallel <= 0 {
		return Estimate{}, fmt.Errorf("missing model metadata")
	}
	if count, _ := f.Uint("split.count"); count > 1 {
		return Estimate{}, fmt.Errorf("split models unsupported")
	}
	var e Estimate
	e.Method = "gguf:" + f.Arch()

	// Layer layout. block_count may include multi-token-prediction blocks
	// (nextn_predict_layers) that llama.cpp never loads.
	nLayerAll64, _ := f.Uint("block_count")
	if nLayerAll64 == 0 || nLayerAll64 > 4096 {
		return Estimate{}, fmt.Errorf("invalid block count")
	}
	nLayerAll := int(nLayerAll64)
	nLayer := nLayerAll
	if mtp, ok := f.Uint("nextn_predict_layers"); ok && mtp > 0 {
		if mtp >= nLayerAll64 {
			return Estimate{}, fmt.Errorf("invalid MTP block count")
		}
		nLayer = nLayerAll - int(mtp)
		e.Notes = append(e.Notes, fmt.Sprintf("%d MTP block(s) not loaded", mtp))
	}
	pl := parsePlacement(sp.LaunchArgs())
	e.Notes = append(e.Notes, pl.notes...)
	firstGPU, outputOnGPU := pl.firstGPUBlock(nLayerAll)
	if firstGPU > nLayer {
		firstGPU = nLayer
	}

	// Weights: everything except embedding tables, which llama.cpp keeps in
	// host memory (token_embd is the CPU-side input layer; Gemma's
	// per_layer_token_embd is read lazily). Exception: models with tied
	// embeddings (no output.weight) duplicate token_embd onto the GPU as the
	// output projection, so it counts. Then the offload flags: blocks below
	// -ngl, routed experts under --cpu-moe / --n-cpu-moe stay on the host.
	_, hasOutput := f.Tensor("output.weight")
	encoder := isEncoder(f)
	tied := !hasOutput && !encoder
	if tied {
		e.Notes = append(e.Notes, "tied embeddings: token_embd counted in VRAM")
	}
	var vocab uint64
	var weights, host, embed uint64
	var hostBlocks, hostExpertBlocks int
	seenHostBlock := map[int]bool{}
	seenExpertBlock := map[int]bool{}
	for _, t := range f.Tensors {
		b := t.Bytes()
		if t.Name == "token_embd.weight" && len(t.Dims) == 2 {
			vocab = t.Dims[1]
		}
		if b == 0 || b > 1<<43 || weights+host+embed > 1<<43 {
			return Estimate{}, fmt.Errorf("unsupported tensor size or type")
		}
		if isHostEmbedding(t.Name) && !(tied && t.Name == "token_embd.weight") {
			embed += b
			continue
		}
		blk, isBlock := blockIndex(t.Name)
		switch {
		case isBlock && blk >= nLayerAll:
			return Estimate{}, fmt.Errorf("block index exceeds block count")
		case isBlock && blk >= nLayer:
			continue // MTP block: not loaded anywhere
		case isBlock && blk < firstGPU:
			if !seenHostBlock[blk] {
				seenHostBlock[blk] = true
				hostBlocks++
			}
			host += b
		case isBlock && isExpertTensor(t.Name) && pl.expertsOnCPU(blk):
			if !seenExpertBlock[blk] {
				seenExpertBlock[blk] = true
				hostExpertBlocks++
			}
			host += b
		case !isBlock && !outputOnGPU && !isMMProjTensor(t.Name):
			host += b
		default:
			weights += b
		}
	}
	e.WeightsMB, e.HostWeightsMB, e.EmbedMB = mib(weights), mib(host), mib(embed)
	if hostBlocks > 0 {
		e.Notes = append(e.Notes, fmt.Sprintf("-ngl: %d block(s) + their KV on host", hostBlocks))
	}
	if !outputOnGPU {
		e.Notes = append(e.Notes, "-ngl 0: output layer on host")
	}
	if hostExpertBlocks > 0 {
		e.Notes = append(e.Notes, fmt.Sprintf("experts of %d block(s) on host", hostExpertBlocks))
	}
	if vocab == 0 {
		if v, ok := f.Uint("vocab_size"); ok {
			vocab = v
		} else {
			vocab = 32768
			e.Notes = append(e.Notes, "vocab size unknown; assuming 32K for logits buffer")
		}
	}

	// KV cache: only for the blocks that live on the GPU.
	kvBytes, notes := kvCacheBytes(f, sp, nLayer, firstGPU)
	if kvBytes > 1<<43 || vocab > 1<<28 {
		return Estimate{}, fmt.Errorf("invalid KV or vocab metadata")
	}
	e.KVMB = mib(kvBytes)
	e.Notes = append(e.Notes, notes...)

	// Multimodal projector: fully resident plus encoder buffers.
	if sp.MMProj != "" {
		if st, err := os.Stat(sp.MMProj); err == nil {
			e.MMProjMB = mib(uint64(st.Size())) + mmprojBufMB
		} else {
			return Estimate{}, err
		}
	}

	e.OverheadMB = cudaContextMB
	if !encoder && outputOnGPU {
		e.OverheadMB += mib(uint64(nUbatch) * vocab * 4) // logits
	}
	e.TotalMB = e.WeightsMB + e.KVMB + e.MMProjMB + e.OverheadMB
	return e, nil
}

// isMMProjTensor guards against projector tensors that some converters
// leave in the main file; they are not part of the output layer.
func isMMProjTensor(name string) bool {
	return strings.HasPrefix(name, "v.") || strings.HasPrefix(name, "mm.")
}

// isEncoder reports embedding-only models (BERT family): no logits, no
// output projection.
func isEncoder(f *gguf.File) bool {
	if v, ok := f.KV[f.Arch()+".attention.causal"].(bool); ok && !v {
		return true
	}
	return strings.Contains(f.Arch(), "bert")
}

func isHostEmbedding(name string) bool {
	return name == "token_embd.weight" || name == "per_layer_token_embd.weight" ||
		strings.HasPrefix(name, "token_types") || name == "position_embd.weight"
}

// kvCacheBytes sizes the KV cache for ctx tokens, walking the layer layout:
// sliding-window layers hold only the window, shared-KV layers hold nothing,
// hybrid (SSM / linear attention) layers hold a small recurrent state.
// n is the number of loaded blocks (MTP blocks excluded); blocks below
// firstGPU keep their cache on the host and are not counted.
func kvCacheBytes(f *gguf.File, sp *Spec, n, firstGPU int) (uint64, []string) {
	var notes []string
	if n <= 0 {
		return 0, []string{"block_count missing; KV cache not estimated"}
	}
	nLayer := uint64(n)
	ctx := uint64(sp.Ctx)

	headCount, _ := f.Uint("attention.head_count")
	embd, _ := f.Uint("embedding_length")
	kvHeads, ok := f.Uints("attention.head_count_kv", n)
	if !ok {
		kvHeads = make([]uint64, n)
		for i := range kvHeads {
			kvHeads[i] = headCount
		}
	}
	if len(kvHeads) < n {
		return ^uint64(0), nil
	}
	keyLen, ok := f.Uint("attention.key_length")
	if !ok && headCount > 0 {
		keyLen = embd / headCount
	}
	valLen, ok := f.Uint("attention.value_length")
	if !ok {
		valLen = keyLen
	}
	keyLenSWA, ok := f.Uint("attention.key_length_swa")
	if !ok {
		keyLenSWA = keyLen
	}
	valLenSWA, ok := f.Uint("attention.value_length_swa")
	if !ok {
		valLenSWA = valLen
	}

	// Which layers are sliding-window.
	swa := make([]bool, n)
	if nSWA, ok := f.Uint("attention.sliding_window"); ok && nSWA > 0 && nSWA < ctx {
		if pattern, ok := f.Bools("attention.sliding_window_pattern"); ok && len(pattern) > 0 {
			for i := range swa {
				swa[i] = pattern[i%len(pattern)]
			}
		} else if period, ok := f.Uint("attention.sliding_window_pattern"); ok && period > 0 {
			// Gemma 3 style: every period-th layer is global.
			for i := range swa {
				swa[i] = uint64(i+1)%period != 0
			}
		} else {
			notes = append(notes, "unknown sliding window pattern; reserving full context")
		}
	}
	nSWA, _ := f.Uint("attention.sliding_window")

	// Layers without their own cache.
	shared, _ := f.Uint("attention.shared_kv_layers")    // Gemma 4: last N layers reuse KV
	fullInterval, _ := f.Uint("full_attention_interval") // Qwen3.5 / Qwen3-Next hybrid

	if shared >= nLayer || fullInterval > nLayer || keyLen == 0 || valLen == 0 || keyLenSWA == 0 || valLenSWA == 0 {
		return ^uint64(0), nil
	}
	bytesK, bytesV := cacheTypeBytes(sp.LaunchArgs())
	var total float64
	var recurrent int
	for i := firstGPU; i < n; i++ {
		if shared > 0 && uint64(i) >= nLayer-shared {
			continue
		}
		if fullInterval > 0 && uint64(i+1)%fullInterval != 0 {
			recurrent++
			continue
		}
		if kvHeads[i] == 0 {
			return ^uint64(0), nil
		}
		tokens := ctx
		kl, vl := keyLen, valLen
		if swa[i] {
			kl, vl = keyLenSWA, valLenSWA
			if w := nSWA*uint64(sp.Parallel) + swaPad; w < tokens {
				tokens = w
			}
		}
		perTok := float64(kvHeads[i]) * (float64(kl)*bytesK + float64(vl)*bytesV)
		total += perTok * float64(tokens)
	}

	// Recurrent state for hybrid layers: per slot, inner_size x state_size f32
	// plus the conv window.
	if recurrent > 0 {
		inner, _ := f.Uint("ssm.inner_size")
		state, _ := f.Uint("ssm.state_size")
		conv, _ := f.Uint("ssm.conv_kernel")
		if inner == 0 || state == 0 || conv == 0 {
			return ^uint64(0), nil
		}
		perLayerSlot := float64(inner) * 4 * (float64(state) + float64(conv))
		total += perLayerSlot * float64(recurrent) * float64(sp.Parallel)
	}
	if total > 1<<43 {
		return ^uint64(0), nil
	}
	return uint64(total), notes
}

// cacheTypeBytes reads -ctk/-ctv from the model args; default f16.
func cacheTypeBytes(args []string) (k, v float64) {
	k, v = 2, 2
	get := func(i int, flag string) (string, bool) {
		a := args[i]
		if val, ok := strings.CutPrefix(a, flag+"="); ok {
			return val, true
		}
		if a == flag && i+1 < len(args) {
			return args[i+1], true
		}
		return "", false
	}
	for i := range args {
		for _, flag := range []string{"-ctk", "--cache-type-k"} {
			if val, ok := get(i, flag); ok {
				if b := gguf.CacheTypeBytes(val); b > 0 {
					k = b
				}
			}
		}
		for _, flag := range []string{"-ctv", "--cache-type-v"} {
			if val, ok := get(i, flag); ok {
				if b := gguf.CacheTypeBytes(val); b > 0 {
					v = b
				}
			}
		}
	}
	return k, v
}

// String renders the breakdown on one line.
func (e Estimate) String() string {
	if e.TotalMB <= 0 {
		return "unknown [" + strings.Join(e.Notes, "; ") + "]"
	}
	s := fmt.Sprintf("%d MB (%s: weights %d + kv %d + mmproj %d + overhead %d; host embeddings %d",
		e.TotalMB, e.Method, e.WeightsMB, e.KVMB, e.MMProjMB, e.OverheadMB, e.EmbedMB)
	if e.HostWeightsMB > 0 {
		s += fmt.Sprintf(", host weights %d", e.HostWeightsMB)
	}
	s += ")"
	if len(e.Notes) > 0 {
		s += " [" + strings.Join(e.Notes, "; ") + "]"
	}
	return s
}
