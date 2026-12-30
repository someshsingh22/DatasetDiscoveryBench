#!/usr/bin/env bash
# Idempotent, rootless setup of the RepairLLaMA Java evaluation harness (JDK 8 + JDK 17, Maven, Perl, Defects4J,
# HumanEval-Java, elle-elle-aime) under ${RL_ROOT:-/mnt/localssd/ddb/repairllama-harness}.
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
export RL_ROOT="${RL_ROOT:-/mnt/localssd/ddb/repairllama-harness}"
export RL_JDK17="${RL_JDK17:-$RL_ROOT/envs/jdk17}"
export MAMBA_ROOT_PREFIX="$RL_ROOT/mm"
export CONDA_PKGS_DIRS="$RL_ROOT/pkgs"
export PERL_CPANM_HOME="$RL_ROOT/cpanm"

PIN_FRAMEWORK=de1d8464232176f1d4f56ead37e1c935c1c31d80  # ASSERT-KTH/elle-elle-aime
PIN_D4J=918954d077b590606a2a197fbce2f865cc9c2d9c        # ASSERT-KTH/defects4j
PIN_HEJ=1f2e51909f3b35a16cb25017f751b255c1bef0ad        # ASSERT-KTH/human-eval-java

if [[ -f "$RL_ROOT/.ready" && -x "$RL_JDK17/bin/java" && -x "$RL_ROOT/envs/jvm/bin/java" \
      && -s "$RL_ROOT/samples_humanevaljava.jsonl" && -s "$RL_ROOT/samples_defects4j.jsonl" ]]; then
  exit 0
fi

mkdir -p "$RL_ROOT"/{bin,src,envs,pkgs,mm,m2,perl5,tmp}

MAMBA_BIN="${MAMBA:-}"
if [[ -z "$MAMBA_BIN" || ! -x "$MAMBA_BIN" ]]; then
  for cand in /mnt/localssd/ddb-tools/bin/micromamba "$RL_ROOT/bin/micromamba" /opt/conda/bin/mamba; do
    if [[ -x "$cand" ]]; then MAMBA_BIN="$cand"; break; fi
  done
fi
if [[ -z "$MAMBA_BIN" || ! -x "$MAMBA_BIN" ]]; then
  MAMBA_BIN="$RL_ROOT/bin/micromamba"
  curl -fsSL --retry 3 -o "$MAMBA_BIN" \
    "https://github.com/mamba-org/micromamba-releases/releases/download/2.0.5-0/micromamba-linux-64"
  chmod +x "$MAMBA_BIN"
fi

# 1a) JDK 8 + Maven + Perl + Defects4J build tools
if [[ ! -x "$RL_ROOT/envs/jvm/bin/java" ]]; then
  "$MAMBA_BIN" create -y -p "$RL_ROOT/envs/jvm" -c conda-forge --override-channels \
    openjdk=8 maven dos2unix perl perl-app-cpanminus subversion git curl unzip make wget gcc_linux-64
fi

# 1b) JDK 17 for elle-elle-aime jars (extractor.jar + gumtree-spoon-ast-diff.jar)
if [[ ! -x "$RL_JDK17/bin/java" ]]; then
  "$MAMBA_BIN" create -y -p "$RL_JDK17" -c conda-forge --override-channels openjdk=17
fi

export JAVA_HOME="$RL_ROOT/envs/jvm"
export CC="$RL_ROOT/envs/jvm/bin/x86_64-conda-linux-gnu-gcc"
export PERL5LIB="$RL_ROOT/perl5/lib/perl5${PERL5LIB:+:$PERL5LIB}"
export PATH="$RL_ROOT/envs/jvm/bin:$RL_ROOT/perl5/bin:$PATH"

# 2) Pinned benchmark framework + benchmark checkouts
clone_pin() {
  if [[ ! -d "$2/.git" ]]; then git clone -q "$1" "$2"; fi
  git -C "$2" fetch -q origin 2>/dev/null || true
  git -C "$2" checkout -q "$3"
}
clone_pin https://github.com/ASSERT-KTH/elle-elle-aime.git "$RL_ROOT/src/framework" "$PIN_FRAMEWORK"
clone_pin https://github.com/ASSERT-KTH/defects4j.git "$RL_ROOT/src/framework/benchmarks/defects4j" "$PIN_D4J"
clone_pin https://github.com/ASSERT-KTH/human-eval-java.git "$RL_ROOT/src/framework/benchmarks/human-eval-java" "$PIN_HEJ"

# 3) Defects4J Perl dependencies and project repos
D4J="$RL_ROOT/src/framework/benchmarks/defects4j"
if [[ ! -f "$RL_ROOT/perl5/.deps_done" ]]; then
  mkdir -p "$RL_ROOT/shim"
  echo '#include <locale.h>' > "$RL_ROOT/shim/xlocale.h"
  export CPATH="$RL_ROOT/shim"
  (cd "$D4J" && cpanm --notest -l "$RL_ROOT/perl5" --installdeps .)
  touch "$RL_ROOT/perl5/.deps_done"
fi
if [[ ! -f "$D4J/.init_done" ]]; then
  (cd "$D4J" && ./init.sh) && touch "$D4J/.init_done"
fi
"$D4J/framework/bin/defects4j" info -p Lang | head -3
ls "$RL_ROOT/src/framework/gumtree-spoon-ast-diff.jar" >/dev/null
"$RL_JDK17/bin/java" -version >/dev/null 2>&1

# 4) Extract single-function benchmark samples (fails loudly if 0 bugs extracted)
cd "$HERE"
if [[ ! -s "$RL_ROOT/samples_humanevaljava.jsonl" ]]; then
  uv run python eval.py --make-samples humanevaljava "$RL_ROOT/samples_humanevaljava.jsonl" 8
fi
if [[ ! -s "$RL_ROOT/samples_defects4j.jsonl" ]]; then
  uv run python eval.py --make-samples defects4j "$RL_ROOT/samples_defects4j.jsonl" 16
fi
[[ -s "$RL_ROOT/samples_humanevaljava.jsonl" && -s "$RL_ROOT/samples_defects4j.jsonl" ]] || {
  echo "empty benchmark sample file" >&2
  exit 1
}
touch "$RL_ROOT/.ready"
echo "DDB_HARNESS_READY=$RL_ROOT"
