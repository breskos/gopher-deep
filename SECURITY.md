# Security

## Report a problem

Please do not open a public issue. Use **Report a vulnerability** on the [Security page](https://github.com/breskos/gopher-deep/security) of the repository. Describe how to reproduce the problem and which version you use.

| Version | Fixes |
| --- | --- |
| latest release | yes |
| older releases | no, please update |

You get an answer within a week.

## What to expect

- **Model files, tokenizers and data files** may come from strangers. The readers check them, reserve memory only for data that exists, and are fuzz-tested. A file that causes a panic or uses far more memory than its size suggests is a security problem.
- **Chat templates** in model files are programs. They run in an interpreter that cannot reach files, the network or the program, with limits on steps, depth, the size of strings and the total work. A template that crashes the program, hangs it or fills its memory is a security problem.
- **PyTorch files** are parsed, never executed; only tensors are accepted.
- **A trained network** from a stranger can still give wrong answers on purpose. No check can find that.
- **The checksum** in files of `persist.SaveModel` finds damage, not manipulation. Sign files that pass through untrusted hands.
- **`serve` and the server of `language`** limit the size and number of requests, but have no login and no encryption. Put a reverse proxy with authentication and TLS in front of them.
- **Corrections** at `/feedback` become training data. Only people you trust should reach this address, and the file with the corrections contains the inputs of your users.
