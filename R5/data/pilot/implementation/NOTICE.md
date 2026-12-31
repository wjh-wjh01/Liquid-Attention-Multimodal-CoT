# Scope, authorship and external sources

The package in src/ctmcot and the command-line workflows are a fresh implementation from the mathematical specification in *Continuous-Time Dynamics for Multimodal Chain-of-Thought Reasoning*. Code preparation, implementation and tests used AI assistance. Review the source and confirm authorship and licensing before a public release.

The studies directory retains and adapts the project's earlier numerical controls, graph experiments, derived aggregate tables, image feature extraction and plotting scripts. Those materials have a different provenance from the newly authored full-model implementation. The original 7B training repository, trained models and review log were not available for this implementation.

The repository uses third-party APIs and standard numerical methods. It contains no vendored model repository or upstream MCOUT training source. Relevant references include:

* [Neural Ordinary Differential Equations](https://arxiv.org/abs/1806.07366), Chen et al.
* [Liquid Time-constant Networks](https://arxiv.org/abs/2006.04439), Hasani et al.
* [Dormand and Prince, 1980](https://doi.org/10.1016/0771-050X(80)90013-3), embedded Runge–Kutta coefficients.
* [MCOUT](https://arxiv.org/abs/2508.12587) and [OmniMod](https://github.com/Hanhpt23/OmniMod), Pham and Ngo. Used for baseline context and the separate static configuration audit.
* [Qwen2.5-7B-Instruct](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct), [CLIP ViT-L/14](https://huggingface.co/openai/clip-vit-large-patch14), [Transformers](https://github.com/huggingface/transformers), [PEFT](https://github.com/huggingface/peft) and [PyTorch](https://pytorch.org/).
* Dataset links and conversion limits appear in [DATA.md](docs/DATA.md) and the [study guide](studies/README.md).

The MIT grant covers repository code and documentation to the extent controlled by the contributors. External datasets, downloaded weights, third-party software, manuscripts and derived assets retain their respective terms. Verify the relevant terms before redistributing results or adapters.
