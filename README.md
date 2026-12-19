# residual

Lossless delta codec for fine-tuned model weights.

Background: [docs/concepts.md](docs/concepts.md).

## Prior work

**Lossless compression of whole models**
- M. Hershcovitch et al. *Lossless and Near-Lossless Compression for Foundation Models.* 2024. [arXiv:2404.15198](https://arxiv.org/abs/2404.15198)
  The exponent is the compressible part of a float, and the mantissa is close to random. Precursor to ZipNN.
- M. Hershcovitch et al. *ZipNN: Lossless Compression for AI Models.* IEEE Cloud 2025. [arXiv:2411.05239](https://arxiv.org/abs/2411.05239)
  Separates the exponent and Huffman-codes it: ~33% smaller on bf16 models (≈1.5×). Also discusses XOR deltas between model versions.
- T. Zhang et al. *70% Size, 100% Accuracy: Lossless LLM Compression for Efficient GPU Inference via Dynamic-Length Float (DFloat11).* NeurIPS 2025. [arXiv:2504.11651](https://arxiv.org/abs/2504.11651)
  Entropy-codes bf16 exponents to ~70% of the size, with GPU decompression for inference.

**Lossless delta compression**
- D. Waddington, C. Constantinescu. *Lossless Compression for LLM Tensor Incremental Snapshots.* 2025. [arXiv:2505.09810](https://arxiv.org/abs/2505.09810)
  Byte grouping + Huffman, with deltas between training checkpoints.
- Z. Wang et al. *ZipLLM: Efficient LLM Storage via Model-Aware Synergistic Data Deduplication and Compression.* NSDI 2026. [arXiv:2505.06252](https://arxiv.org/abs/2505.06252) · [code](https://github.com/ds2-lab/ZipLLM)
  **BitX**: XOR of fine-tune vs base, then zstd, plus tensor deduplication. 54% reduction over 3,048 Hugging Face models. No context modeling, arithmetic coding or structure detection.

**Lossy delta compression**
- J. Liu et al. *BitDelta: Your Fine-Tune May Only Be Worth One Bit.* NeurIPS 2024. [arXiv:2402.10193](https://arxiv.org/abs/2402.10193)
  Quantizes the delta to 1 bit per weight plus a scale.
- Y. Jiang et al. *DeltaDQ: Ultra-High Delta Compression for Fine-Tuned LLMs via Group-wise Dropout and Separate Quantization.* 2024. [arXiv:2410.08666](https://arxiv.org/abs/2410.08666)
  Group-wise dropout + separate quantization of the delta, 16× to 512×.
- J. Li et al. *D-QRELO: Training- and Data-Free Delta Compression for Large Language Models via Quantization and Residual Low-Rank Approximation.* Findings of ACL 2026. [arXiv:2604.16940](https://arxiv.org/abs/2604.16940)
  1-bit quantization + a low-rank residual. Finding: more SFT data → larger delta magnitude, singular values and entropy.
