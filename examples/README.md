# Versioned model metadata

The file `sd35-large.metadata.json` supports reproducible generation of the SD3.5 Large topology when model file downloads require authentication.

The target is `stabilityai/stable-diffusion-3.5-large` at commit `371acb7e6e7999a3f8b9e17e4582105f3633a0ef`. The source bytes were read from the public copy `frankjoshua/stable-diffusion-3.5-large` at commit `ceddf0a7fdf2064ea28e2213e3b84e4afa170a0f`. Each of the seven configuration files and the Transformer weight index matched the Git blob OID published in the official target's file tree.

This snapshot contains JSON configuration and tensor-to-shard names. It contains no model weights, tokenizer vocabulary or executable Python. The official repository's license and usage terms remain applicable to the model. The snapshot records source URLs for attribution and reproducibility.

The loader validates the stored SHA-256 and Git blob OID against its content. These fields are local integrity checks. The acquisition record is unsigned. Run the following from the repository root to recheck the public-copy bytes against the live official tree at the pinned commit.

~~~bash
python tests/sd3_provenance.py
~~~
