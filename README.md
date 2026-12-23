# domain-check

Find short, pronounceable names for `.dev` and `.app` domains. `domain-check` generates four- to six-letter names, filters out known English words, and checks a random sample against Google Registry’s Registration Data Access Protocol (RDAP) service.

## Quick start

You’ll need [uv](https://docs.astral.sh/uv/), Python 3.14 or newer, and internet access for registry lookups. From the repository root, run:

```sh
uv sync --locked
uv run python -m domain_check.phono
```

The `domain-check` console command currently prints a greeting. Use the module command above to run the checks.

By default, the checker samples up to 60 names of each length and checks both extensions, for up to 360 domain lookups. It prints a summary of response codes and lists potential matches in the terminal.

## Read the results

Each completed run **replaces `available_domains.csv`** in the current directory. Copy the file first if you want to keep earlier results.

```csv
domain,stem,tld,length,pattern,sonority_score,rdap_status
voen.app,voen,app,4,CVVC,4.650,404
```

The `stem` is the name before the dot. In `voen`, the letters follow the pattern `CVVC`: consonant, vowel, vowel, consonant. The `sonority_score` estimates how easy the stem is to pronounce.

Only HTTP `404` responses appear in the CSV. A `404` means the registry returned no registration record at the time of the lookup. **Confirm availability and pricing with a registrar** before choosing a name. A domain missing from the CSV may have been skipped by random sampling or affected by a failed lookup.

## Customize a run

Edit the constants in [src/domain_check/phono.py](src/domain_check/phono.py) before running the module:

- `SAMPLE_PER_LENGTH`: lower this from `60` to make fewer requests. For example, `5` checks up to 30 domains across the three lengths and two extensions.
- `SEED`: set an integer to repeat the sample when the candidate pool and its order stay the same. The default is `None`.
- `OUTPUT_CSV`: choose a different destination for the results.
- `DICT_PATH`: supply an additional word list with one word per line. The checker always uses the English `wordfreq` list and also reads `/usr/share/dict/words` when present.

## Run the tests

```sh
uv run python -m unittest discover -s tests
```
