# Vitis Quantization Pitfalls

| Error / symptom | Cause | Fix |
|-----------------|-------|-----|
| `CALIB_RESULT_MISMATCH` | test/deploy without `--no_hw_target` while calib used it | Add `--no_hw_target` to all test/deploy steps |
| `torch.load(..., weights_only=)` TypeError | PyTorch 1.12 in Vitis Docker | Remove `weights_only` from load calls |
| Cosine = 0 on vision_test | Same as above | Fix flags, re-run from vision_test |
| `compile` skipped | No `*_int.xmodel` after failed deploy | Fix deploy first |
| `FAIL: no DPU subgraph` on board | Using raw `*_int.xmodel` not compiled | Use `compiled/blip1_vision.xmodel` |
| `arch.json` compile fail | Board fingerprint JSON lacks `target` | Use KV260 compiler arch or `compile_arch.json` |
| AdaQuant "hangs" | 500 subset ≈ 16h | Use `fast_finetune_subset 128` |
| Missing `transformers` in container | Fresh Docker | `blip1_itm/scripts/setup_deps.sh` |
| BLIP cosine ~0.08–0.13 | ViT PTQ hard; may still export | Board ITM test; consider more calib |
