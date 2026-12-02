# NEXUS free-model engineering agent

This is an additive Python 3.9+ prototype, independent of the local Rust/Metal inference stack.
It can work on a separate checkout of NEXUS or another Git repository, including a local
backtester. No external Python packages are required.

## Run

Set EXPLABS_API_KEY in your shell (never commit it). Create a clean research worktree of the
target repo. For example, from NEXUS:

    git worktree add -b research/local ../nexus-research HEAD
    python3 nexus_agent.py --repo ../nexus-research --share-code \
      --model amazon/ergo-1.0:free \
      --task "Inspect the Rust inference engine, propose and implement one measurable improvement, add a regression test, and run the checks." \
      --test 'check=["cargo","check","--release","--bin","hydra_apex"]' \
      --test 'test=["cargo","test","--release","--bin","hydra_apex"]'

For a separate backtester repo, use its clean worktree as --repo and supply its real
build and backtest commands as named --test JSON arrays. NEXUS does not contain that
backtester. The agent discovers source files and can add strategy files, but it needs
an actual local simulator and commands to obtain metrics. Do not expose final holdout
data/results to iterative research. Keep live broker accounts disconnected.

The default asks for confirmation before edits and commands. Optional --auto-edits and
--auto-tests remove those prompts. Commands are user-provided argument arrays, not
arbitrary model-authored shell strings. This is NOT an OS sandbox: tests can execute
generated code with your permissions, so use a separate account or isolated machine
for unattended use. Source and command output go to the external provider; inspect
its data terms and only use code/data you are permitted to share. Secret filtering is
best effort. Do not place secrets in the target checkout.

Free aliases only, fallback disabled, one route attempt, no client retry. A nonzero or
missing reported cost stops the run AFTER the response; only the provider's free-only
routing or a verified account-side spend cap can prevent charges before execution.
Reported token and step budgets are local limits, not a quota guarantee; the last
request can overshoot the token budget through input tokens. No automatic Git commits,
pushes, live trading, model downloads, or deployment. Review all changes before merging.

    python3 -m unittest -v test_nexus_agent

The agent uses a simple JSON action protocol rather than assuming native tool calling.
It uses one chosen model per run. Multi-model review, structured simulator results,
persistent experiment tracking and a sealed holdout runner are future integrations,
not implemented in this prototype.
