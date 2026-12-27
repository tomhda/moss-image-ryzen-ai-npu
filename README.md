**OBSOLETE — No longer recommended.**

This implementation is no longer competitive. A faster, independently developed alternative is available at [Artlite](https://github.com/artlite-project/artlite/blob/main/docs/models/moss-image.md).

[Artlite](https://github.com/artlite-project/artlite/blob/main/docs/models/moss-image.md) is the better choice in every respect.

2026-12-27

| 1024×1024, 4 steps · Ryzen AI 7 PRO 350 | This release | Artlite | Time saved | Artlite speedup |
| --- | ---: | ---: | ---: | ---: |
| Model loading, prompt encoding and generation | 144 s | **48 s** | 96 s | **3.00×** |
| Model loading and generation with a cached prompt | 99 s | **26 s** | 73 s | **3.81×** |

## License

Apache-2.0 ([LICENSE](LICENSE)). MOSS-Image-SFT, the 4-step LoRA and AMD's FLUX.2-klein NPU release are Apache-2.0. Ryzen AI Software is installed from AMD under its own license and is not included. See [NOTICE.md](NOTICE.md).
