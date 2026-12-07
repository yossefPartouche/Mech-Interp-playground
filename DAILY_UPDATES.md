### Log

## `gpt2`

This folder is dedicated to practicing implementing from scratch the GPT2 model, this mainly considers the implementation side, less so on the theory, sometimes python/pytorch coding theory is dicussed to obtain more context on certain functions and what happens under the hood.

## 2026-08-18 — `gpt2/01_token_embeddings.ipynb`
Implemented token embeddings from scratch.
- Built a toy example with hardcoded values, explored resulting tensor shapes.
- Compared `nn.Embedding` (module-level) vs. raw `torch` tensors — noted `.shape`
  behaves differently between them.
- Implemented `class TokenEmbedding(nn.Module)`.

## 2026-08-18 - `gpt2/02_pos_embedding.ipynb`
- Implemented position embedding from scratch

## 2026-08-20 - `gpt2/03_token__plus_pos.ipynb`
- Implemented the merging of the positonal embeddings and the token embedding.
- Covered the terminology of `overloading` and how it's relevant here.
- Explained with examples of how the `forward()` function is where the bulk of the transformer logic is written out, without making it hard to read through implementation logic.


## 2026-08-21 - `gpt2/04_layer_norm.ipynb`
- Implemented Layer Normalisation
- Expanded on the fundemental data structure `torch.tensor` and how it expands dimensions.

## 2026-08-23 - `gpt2/05_linear_proj.ipynb`
- Implemented the a basic fully connected network to expand the embedding space by `3x` its original size to prepare for Attention mechanism
- Note to self that this name is a bit misleading since it's not the standard projection operation but rather an affine transformation.
  
## 2026-08-23 - `gpt2/06_split_reshape.ipynb`
- Implemented the isolated component which splits the projected data into the Query, Key and Value components.
- Then reshape each of these components to be divided according to the number of attention heads and change the perspective of the dimensions.
- Finally, practiced an implementation from scratch from the begginging of what was learnt.

## 2026-08-29 - `gpt2/07_attention_mech.ipynb`
- Implemented the attention mechanism focusing the usage on the following functions `@`, `.transpose()`, `torch.tril()`, `torch.softmax()`
- Explained the reasons masking is done in this stage, and then went into more details in the implementations of masking.
- Finally reimplemented the full Transformer model up until completing this section.

## 2026-08-29 - `gpt2/08_concat.ipynb`
- In this section we reviewed some of the operations used in section `gpt2/06_split_reshape.ipynb` with a deep dive into the way data is stored in the RAM by comparison to its Tensor representation, and understand what the `.transpose()` does to our data and why need to be careful when applying it and trying to use the `.view()` without moving and "recallibrating" the date in the RAM. 
- Finally implemented the rest of the transformer including the residual aspect of the data using a visual diagram provided to complete the task, as most of the operations have already been covered. 
- Realised that a new `nn.LayerNorm` should be initialised **EVERYTIME** we apply layer norm in another section of the model to enable more learning parameters. 

## 2026-11-07 - `gpt2-raw-tensors/gpt2-raw.py`

- Implemented the LayerNorm class with forward method for normalizing tensor data.
- Added the Attention class including the apply_causal_mask method which applies causal masking to attention scores.
- Updated the main script to include PositionEmbed and Embed classes, and added a show helper function to display tensor shapes, means, standard deviations, and token values.

## 2026-11-07 - `gpt2-raw-tensors/gpt2-raw.py`
- Implemented the `MLP` function using `einops.einsum` for matrix multiplications, addressing challenges with traditional PyTorch operations.
- Explored the benefits of `einops.einsum`, such as improved readability and easier debugging by defining dimensions explicitly.
- Covered the necessity of initializing a new `nn.LayerNorm` instance every time layer normalization is applied to ensure unique learnable parameters for each section.
- **Review:** Understood that GELU with the tanh approximation was chosen due to its compatibility with GPT-2 and its performance benefits in Transformers, but did not delve into specific comparative advantages over other activation functions.

## 2026-11-08 - `gpt2-raw-tensors/gpt2-raw.py`
- Implemented a `TransformerBlock` class, which includes LayerNorm and Attention mechanisms.
- Created a `DemoTransformer` model that stacks multiple TransformerBlocks to form a complete mini Transformer architecture.
- Added utility functions (`check_components`, `check_block`, `check_model`) to verify the flow of data through each component.


## 2026-11-14 - `gpt2-raw-tensors/gpt2-raw.py`
- Deleted the `gpt2-raw.py` file, as it was replaced by a more structured approach using `DemoTransformer`.
- Understood that `DemoTransformer` provides a modular and scalable structure for experimenting with GPT-2's mechanics.
- **Review:** Realised that while `LayerNorm` handles normalization during training by adjusting parameters to reduce loss, the specifics of this process were not fully covered in the Q&A.

## 2026-11-14 - `scripts/playground.py`
- Added a `generate()` function for greedy sampling and temperature sampling.
- Explored that during greedy sampling, the token with the highest logit is chosen as the next token.
- Realised that temperature sampling introduces more randomness by scaling the logits before selecting the next token.

## 2026-11-14 - `experiments/README.md`
- Created a new `README.md` file for experiments, detailing one folder per question and how to structure each experiment.
- Covered the importance of freezing finished experiments in separate folders.

## 2026-11-14 - `experiments/001_logit-lens-eiffel-tower/run.py`
- Implemented functions to visualize top tokens, heatmap, and table for the logit lens experiment.
- Explored how these visualizations can help in understanding which layers start predicting specific words.
