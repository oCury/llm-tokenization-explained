# Data

## `tinyshakespeare.txt`

A single plain-text file (1,115,394 bytes) with a collection of Shakespeare's plays,
used as the training corpus for the BPE tokenizer in Part 1.

- **Source:** the `data/tinyshakespeare/input.txt` file of Andrej Karpathy's
  [`char-rnn`](https://github.com/karpathy/char-rnn) repository, downloaded from
  <https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt>.
- **Verified:** that URL answered `200` with 1,115,394 bytes when this repo was built
  (2026-11-28), and the downloaded file is byte-for-byte identical to the one here.
  SHA-256: `86c4e6aa9db7c042ec79f339dcb96d42b0075e16b8fc2e86bf0ca57e2dc565ed`.
- **Why this file:** it is small enough to train a 512-token BPE in pure Python in
  about a second, it is the same corpus as the sibling repo
  [`llm-pretraining-explained`](https://github.com/oCury/llm-pretraining-explained), and
  the text itself is old enough to be free to use.
- **Licence note:** Shakespeare's text is in the public domain. The `char-rnn` README declares
  the repository MIT licensed (its "License" section says MIT), but the repository has no
  `LICENSE` file and GitHub's metadata detects none. This repo therefore credits the source
  and claims nothing about the file's packaging. If you redistribute it, link back to the
  source above.
- **What is in it (measured):** 65 distinct byte values, all of them plain ASCII (the
  largest byte is 122, a lowercase `z`). That is why every merge in Part 1 is made of
  English-looking pieces, and why this tokenizer has never seen an accent or an emoji.

You can check the file yourself:

```bash
shasum -a 256 data/tinyshakespeare.txt
```
