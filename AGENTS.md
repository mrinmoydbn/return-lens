# Engineering rules

- Support Python 3.11+ and verify Windows x64 with Python 3.14. Install dependencies from prebuilt wheels using `--only-binary=:all:`.
- Use strict Pydantic v2 models for typed records and public scoring results.
- Keep model inputs point-in-time. Use the focal claim's observed fields and history strictly earlier than its timestamp. Keep labels and evidence out of model inputs. Split data chronologically and fit preprocessing on training data only.
- Seed synthetic generation and stochastic model components. Keep pytest offline and use temporary directories for test data and artifacts.
- Put application modules under `src/return_lens/` and keep setup, commands, and behavior in README.md current.
