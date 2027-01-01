#!/usr/bin/env bash
# No Python is used for job execution or resumption.
set -euo pipefail
export LC_ALL=C
shopt -s nullglob
die() { printf 'Error: %s\n' "$*" >&2; exit 1; }
usage() {
    printf '%s\n' 'Usage: bash relax_z220_series.sh SCRATCH_DAT --L {4|6|8|10|12|14} [--out DIR]' \
        '                      [--point {next|all|0..10}] [--start-prefix z220_JOBID] [--dry-run]'
}
if [[ ${1:-} == --help || ${1:-} == -h ]]; then usage; exit 0; fi
[[ $# -ge 1 ]] || { usage >&2; exit 2; }
dat=$(cd -- "$1" && pwd -P) || die "cannot access original DAT: $1"
shift
L= out=series_out_z220 point=next override= dry=0
while (( $# )); do
    case "$1" in
      --L|--out|--point|--start-prefix)
        [[ $# -ge 2 ]] || die "$1 needs an argument"
        case "$1" in
          --L) L=$2;; --out) out=$2;; --point) point=$2;; --start-prefix) override=$2;;
        esac
        shift 2 ;;
      --dry-run) dry=1; shift ;;
      *) die "unknown option: $1" ;;
    esac
done
case "$L" in
    4|6|8|10|12|14) ;;
    *) die "--L must be 4, 6, 8, 10, 12 or 14" ;;
esac
SUB=${SUB:-1}
case "$SUB" in
    1) CHECKERBOARD=0; expected_basis=kasteleyn_2x1_projective_translation_twist_mm ;;
    2) CHECKERBOARD=1; expected_basis=checkerboard_projective_twist_mm ;;
    *) die "SUB must be 1 or 2" ;;
esac
Z=2.2
if [[ -n $override && ! $override =~ ^z220_[a-zA-Z0-9_-]+$ ]]; then
    die "--start-prefix must have the form z220_JOBID"
fi
case "$point" in next|all|[0-9]|10) ;; *) die "invalid --point: $point";; esac

# Existing summary tables have only unquoted scalar fields.
col() {
    awk -F, -v want="$2" '
       NR==1 { for (i=1;i<=NF;i++) if ($i==want) c=i; next }
       NR==2 && c { val=$c; sub(/\r$/,"",val) }
       END { if (NR != 2 || !c || val=="") exit 1; print val }' "$1"
}
checkpoint_step() {
    awk -F= '/^# completed_iterations=[0-9]+\r?$/ {t=$2;sub(/\r$/,"",t);n++}
              END {if(n!=1)exit 1; print t}' "$1"
}
lattice="Lx${L}_Ly${L}_jx1_jn0_jp0"
folder="$dat/$lattice"
[[ -d $folder ]] || die "cannot access size directory: $folder"

eligible_step() {
    local prefix=$1 ck avg report t n dimensions
    ck=${prefix}_checkpoint.csv
    avg=${prefix}_parameters.csv
    report=$prefix.csv
    [[ -s $ck && -s $avg && -s $report ]] || return 1
    t=$(checkpoint_step "$ck") || return 1
    [[ $t =~ ^[1-9][0-9]{0,8}$ ]] && (( t == 6000 )) || return 1
    dimensions=$(awk -F= '
        /^# Lx=/ { x=$2; nx++ }
        /^# Ly=/ { y=$2; ny++ }
        END { if(nx!=1 || ny!=1)exit 1; printf "%d,%d",x,y }' "$ck") || return 1
    [[ $dimensions == "$L,$L" &&
       $(col "$report" Lx) == "$L" && $(col "$report" Ly) == "$L" &&
       $(col "$report" jx) == 1 && $(col "$report" jn) == 0 &&
       $(col "$report" jp) == 0 && $(col "$report" averaged_iterations) == 100 &&
       $(col "$report" parameterization) == "$expected_basis" ]] || return 1
    awk -v z="$(col "$report" z)" 'BEGIN{exit !(z>2.199999999 && z<2.200000001)}' || return 1
    n=$(col "$report" parameters) || return 1
    [[ $n =~ ^[1-9][0-9]*$ ]] || return 1
    awk -v n="$n" -F, '
        FNR==1 { if(NR>1 && k!=n)exit 1; file++; k=0 }
        /^#/ || /^index,label,theta\r?$/ || /^[[:space:]]*$/ {next}
        NF<3 || $1!~/^[0-9]+$/ || $1!=k {exit 1}
        {
            line=$0; sub(/,[^,]*$/,"",line)
            if(file==1)lbl[k]=line
            else if(lbl[k]!=line)exit 1
            k++
        }
        END {if(file!=2 || k!=n)exit 1}' "$ck" "$avg" || return 1
    printf '%s\n' "$t"
}

run=$override
existing="$out/L$L/series.json"
if [[ -f $existing ]]; then
    # Recover the pinned basename without evaluating the JSON as shell input.
    pinned=$(awk '/^  "checkpoint": / {
        if(match($0,/\/z220_[a-zA-Z0-9_-]+_checkpoint[.]csv",$/)) {
            s=substr($0,RSTART+1,RLENGTH-1);sub(/_checkpoint[.]csv",$/,"",s);print s
        }
    }' "$existing")
    [[ $pinned =~ ^z220_[a-zA-Z0-9_-]+$ ]] || die "cannot recover start dataset from $existing"
    [[ -z $run || $run == "$pinned" ]] || die "existing series already uses $pinned; choose a new --out to start over"
    run=$pinned
fi
if [[ -z $run ]]; then
    for ck in "$folder"/z220_*_checkpoint.csv; do
        id=${ck##*/}; id=${id%_checkpoint.csv}
        [[ $id =~ ^z220_[a-zA-Z0-9_-]+$ ]] || continue
        if eligible_step "$folder/$id" >/dev/null; then
            [[ -z $run ]] || die "multiple eligible 6000-step z=2.2 runs; set START_PREFIX=z220_JOBID"
            run=$id
        fi
    done
    [[ -n $run ]] || die "no complete matching z=2.2 dataset at exactly 6000 in $folder (need checkpoint, 100-update average, summary)"
fi
base="$folder/$run"
t0=$(eligible_step "$base") || die "$run is missing matching, complete restart/average data at exactly 6000"
old_ck="${base}_checkpoint.csv"
old_avg="${base}_parameters.csv"
printf 'L=%s: restart from %s, average from %s\n' "$L" "${old_ck##*/}" "${old_avg##*/}"
printf 'Measurement points:'
for ((i=0;i<=10;i++)); do printf ' %d' "$((t0+200*i))"; done
printf '\n'
(( dry == 0 )) || exit 0

here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
mkdir -p -- "$out/L$L"
root=$(cd -- "$out/L$L" && pwd -P)
if command -v flock >/dev/null 2>&1; then
    exec 9>"$root/.series.lock"
    flock -n 9 || die "another runner owns this series: $root"
else
    lock="$root/.series.lockdir"
    mkdir -- "$lock" || die "series is locked: $lock (check active jobs before removing a stale lock)"
    trap 'rmdir -- "$lock" 2>/dev/null || true' EXIT
    trap 'exit 130' INT
    trap 'exit 143' TERM
    trap 'exit 129' HUP
fi

: "${SEED:=12345}" "${OPT_SAMPLES:=10240}" "${FINAL_SAMPLES:=204800}"
: "${OPT_BURN:=500}" "${FINAL_BURN:=2000}" "${LR:=0.03}"
[[ $SEED =~ ^(0|[1-9][0-9]{0,14})$ ]] || die "SEED must be a nonnegative integer (up to 15 digits)"
if [[ -n ${PBS_NODEFILE:-} ]]; then
    MPI_RANKS=$(wc -l < "$PBS_NODEFILE")
else
    MPI_RANKS=${NP:-2}
fi
[[ $MPI_RANKS =~ ^[1-9][0-9]*$ ]] || die "invalid expected MPI rank count"
export OPT_SAMPLES FINAL_SAMPLES OPT_BURN FINAL_BURN LR
PROG=${PROG:-"$here/code_vmc_2d_cdw"}
export PROG
# Write the same manifest layout as the previous launcher; ASCII paths/settings compare byte for byte.
json_string() {
    local s=$1
    s=${s//\\/\\\\}; s=${s//\"/\\\"}
    s=${s//$'\r'/\\r}; s=${s//$'\n'/\\n}; s=${s//$'\t'/\\t}
    printf '"%s"' "$s"
}
manifest=$(mktemp "$root/.manifest.XXXXXXXX")
{
    printf '{\n  "L": %d,\n  "start": %d,\n  "ticks": [\n' "$L" "$t0"
    for ((i=0;i<=10;i++)); do
        if (( i<10 )); then printf '    %d,\n' "$((t0+200*i))"; else printf '    %d\n' "$((t0+200*i))"; fi
    done
    printf '  ],\n  "checkpoint": '; json_string "$old_ck"
    printf ',\n  "baseline_average": '; json_string "$old_avg"
    printf ',\n  "lattice_dir": '; json_string "$lattice"
    printf ',\n  "settings": {\n'
    for k in SEED OPT_SAMPLES FINAL_SAMPLES OPT_BURN FINAL_BURN SUB Z MPI_RANKS LR; do
        printf '    "%s": ' "$k"; json_string "${!k}"
        if [[ $k == LR ]]; then printf '\n'; else printf ',\n'; fi
    done
    printf '  }\n}\n'
} > "$manifest"
if [[ -e $root/series.json ]]; then
    if ! cmp -s -- "$manifest" "$root/series.json"; then
        rm -f -- "$manifest"
        die "existing inputs/settings differ; use the same settings or another --out"
    fi
    rm -f -- "$manifest"
else
    mv -- "$manifest" "$root/series.json"
fi

found=0
for ((i=0;i<=10;i++)); do
    if [[ $point != all && $point != next && $point != "$i" ]]; then continue; fi
    t=$((t0+200*i))
    printf -v st '%08d' "$t"
    dest="$root/step_$st"
    [[ ! -f $dest/done.json ]] || continue
    [[ ! -e $dest ]] || die "not overwriting an incomplete destination: $dest"
    found=1
    if (( i > 0 )); then
        printf -v prev '%08d' "$((t-200))"
        [[ -f $root/step_$prev/done.json ]] || die "finish the preceding point first"
    fi
    restart=$old_ck
    measure=0
    if (( i == 0 )); then
        restart=$old_avg; measure=1
    elif (( i >= 2 )); then
        restart="$root/step_$prev/$lattice/sr${prev}_checkpoint.csv"
    fi
    stage=$(mktemp -d "$root/.attempt_${st}_XXXXXXXX")
    tag="sr$st"
    point_seed=$((SEED+10000019*i))
    printf 'L=%s point %d/10 at %d; log: %s/job.log\n' "$L" "$i" "$t" "$stage"
    if ! env L="$L" RESTART="$restart" OUT="$stage" TAG="$tag" CHECKERBOARD="$CHECKERBOARD" Z="$Z" \
           STEPS=200 AVERAGE=100 SNAPSHOT_EVERY=100 CHECKPOINT_EVERY=100 \
           SNAPSHOT_RELATIVE=1 MEASURE_ONLY="$measure" SEED="$point_seed" \
           bash "$here/run_relax_z220.sh" > "$stage/job.log" 2>&1; then
        die "point $t failed; see $stage/job.log"
    fi
    b="$stage/$lattice/$tag"
    [[ $(col "$b.csv" Lx) == "$L" && $(col "$b.csv" Ly) == "$L" ]] ||
        die "wrong lattice at $t"
    [[ $(col "$b.csv" measure_only) == "$measure" &&
       $(col "$b.csv" averaged_iterations) == "$((100*(1-measure)))" ]] ||
        die "wrong measurement mode or average length at $t"
    [[ -s ${b}_parameters.csv && -s ${b}_cdw_chains.csv ]] ||
        die "missing measurements or averaged coefficients at $t"
    [[ $(col "$b.csv" mpi_ranks) == "$MPI_RANKS" ]] || die "wrong MPI rank count at $t"
    awk -F, -v n="$MPI_RANKS" -v s="$FINAL_SAMPLES" '
        NR==1 { if ($1!="rank" || $2!="samples") bad=1; next }
        { r=NR-2; if ($1 != r || $2 != int(s/n)+(r<s%n)) bad=1; sum+=$2 }
        END { exit (bad || NR!=n+1 || sum!=s) }' "${b}_cdw_chains.csv" ||
        die "wrong rank IDs or sample counts at $t"
    if (( i > 0 )); then
        [[ $(col "$b.csv" restart_completed) == "$((t-200))" &&
           $(checkpoint_step "${b}_checkpoint.csv") == "$t" ]] ||
            die "unexpected checkpoint time at $t"
        printf -v mid '%08d' "$((t-100))"
        [[ -s ${b}_theta_$mid.bin.gz && -s ${b}_theta_$st.bin.gz ]] ||
            die "missing compressed snapshots at $t"
    fi
    printf '{"step":%d,"index":%d,"average":100,"summary":"%s/%s.csv","seed":%d}\n' \
           "$t" "$i" "$lattice" "$tag" "$point_seed" > "$stage/done.json"
    e=$(col "$b.csv" energy_density); v=$(col "$b.csv" v_score); m=$(col "$b.csv" m_cdw_squared)
    mv -- "$stage" "$dest"
    printf 'L=%s, %d: E/N=%s V=%s m²=%s\n' "$L" "$t" "$e" "$v" "$m"
    if [[ $point == next ]]; then break; fi
done
if (( found==0 )); then printf 'No work needed at this point.\n'; fi
