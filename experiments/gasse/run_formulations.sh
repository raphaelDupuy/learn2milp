#!/usr/bin/env bash
#
# Instances of Gasse et al. (2019), BA(1000, 4), in SCIP 10.1 with their
# settings (cuts at the root only, no restarts, 3600 s): their clique
# formulation and the edge formulation through the scip binary, then
# relpscost and the learned rule through mis-benchmark (study settings,
# the same parameters). The four runs of an instance follow each other.
#
# Usage, from the repository root, after experiments/gasse/generate_instances.py
# has written the instances to data/instances/gasse_lp/ba1000_k4:
#   experiments/gasse/run_formulations.sh
#
# Results in experiments/cuts/results/gasse_lp/ (runs.csv, one row per run;
# SCIP's output in scip/), progress in data/logs/gasse_lp.log. About 2 h;
# Windows is kept awake meanwhile. A run already in runs.csv is skipped; a
# run during which the machine slept is discarded and made again.
set -uo pipefail
DIR=data/instances/gasse_lp/ba1000_k4
OUT=experiments/cuts/results/gasse_lp
LOG=data/logs/gasse_lp.log
MODEL=experiments/ba200_k8/models/mlp32_ba1.model
mkdir -p "$OUT/runs" "$OUT/scip" "$(dirname "$LOG")"
printf 'separating/maxrounds = 0\npresolving/maxrestarts = 0\nlimits/time = 3600\n' > "$OUT/gasse.set"

# Keep Windows awake while the flag file exists (at most 6 hours).
flag=$OUT/.awake
touch "$flag"; trap 'rm -f -- "$flag"' EXIT
command -v powershell.exe >/dev/null && powershell.exe -NoProfile -Command "
    \$k = Add-Type -Name Power -Namespace Awake -PassThru -MemberDefinition '[DllImport(\"kernel32.dll\")] public static extern uint SetThreadExecutionState(uint flags);'
    \$k::SetThreadExecutionState([uint32]'0x80000001') | Out-Null
    \$end = (Get-Date).AddHours(6)
    while ((Test-Path -LiteralPath '$(wslpath -w "$flag")') -and ((Get-Date) -lt \$end)) { Start-Sleep -Seconds 30 }
" </dev/null >/dev/null 2>&1 &

table=$OUT/runs.csv
[[ -e $table ]] || echo "instance,run,status,nodes,time_seconds,primal_bound,dual_bound,root_first_lp_bound,root_dual_bound,suspended" > "$table"
RUNS=(clique_lp edges_lp study learned_study)
total=$(( $(ls $DIR/*.mis | wc -l) * ${#RUNS[@]} ))

# One pass over the runs not made yet; the second pass makes again the
# runs discarded because the machine slept.
session_pass() {
k=0; start=$(date +%s)
echo "[$(date '+%Y-%m-%d %H:%M:%S')] start: $total runs, $(( $(wc -l < "$table") - 1 )) already made" >> "$LOG"
for mis in $(ls $DIR/*.mis | sort); do
    base=$(basename "$mis" .mis)
    single=$OUT/runs/.instance_$base; mkdir -p "$single"; ln -sf "$(realpath "$mis")" "$single/" "$(realpath "$mis.meta")" "$single/"
    for run in "${RUNS[@]}"; do
        k=$((k + 1))
        grep -q "^$base,$run," "$table" && continue
        wall0=$(date +%s.%N); up0=$(cut -d' ' -f1 /proc/uptime)
        case $run in
        clique_lp|edges_lp)
            lp=$DIR/$base.lp; [[ $run == edges_lp ]] && lp=$DIR/${base}_edges.lp
            stats=$OUT/scip/${base}__$run.out
            scip -c "set load $OUT/gasse.set read $lp optimize display statistics quit" > "$stats" 2>&1
            row=$(awk -v b="$base" -v r="$run" '
                /^SCIP Status/ && !s {s = ($0 ~ /optimal/) ? "OPTIMAL" : "LIMIT"}
                /^  solving          :/ && !t {t = $3}
                /^  nodes            :/ && !n {n = $3}
                /^  First LP value/ {f = $5}
                /^  Final Dual Bound/ {d = $5}
                /^Primal Bound       :/ {p = $4}
                /^Dual Bound         :/ {q = $4}
                END {printf "%s,%s,%s,%d,%s,%g,%g,%g,%g", b, r, s, n, t, p, q, f, d}' "$stats") ;;
        study|learned_study)
            part=$OUT/runs/${base}__$run.csv
            rule=relpscost; extra=(); [[ $run == learned_study ]] && { rule=mislearned; extra=(--model "$MODEL"); }
            cmake-build-release/mis-benchmark --instances "$single" --rules $rule --settings study --seeds 0 \
                --time-limit 3600 --output "$part" "${extra[@]}" > /dev/null 2> "$part.err"
            row=$(tail -n 1 "$part" | awk -F, -v r="$run" '{printf "%s,%s,%s,%d,%s,%s,%s,%s,%s", substr($1, 1, length($1) - 4), r, $7, $9, $11, $12, $13, $14, $15}') ;;
        esac
        wall=$(echo "$(date +%s.%N) - $wall0" | bc); up=$(echo "$(cut -d' ' -f1 /proc/uptime) - $up0" | bc)
        slept=$(echo "$wall - $up > 30" | bc)
        echo "$row,$slept" >> "$table"
        [[ $slept == 1 ]] && sed -i "\$d" "$table"
        IFS=, read -r _ _ status nodes seconds _ <<< "$row"
        elapsed=$(( $(date +%s) - start )); left=$(( elapsed * (total - k) / k ))
        note=""; [[ $status != OPTIMAL ]] && note="  $status"; [[ $slept == 1 ]] && note="$note  SUSPENDED (made again next pass)"
        printf '[%s] [%2d/%d] %-26s %-13s %7d nodes %7.1f s | elapsed %dh%02d, about %dh%02d left%s\n' \
            "$(date '+%Y-%m-%d %H:%M:%S')" "$k" "$total" "$base" "$run" "$nodes" "$seconds" \
            $((elapsed / 3600)) $((elapsed % 3600 / 60)) $((left / 3600)) $((left % 3600 / 60)) "$note" >> "$LOG"
    done
done
}
session_pass
session_pass
echo "[$(date '+%Y-%m-%d %H:%M:%S')] gasse_lp session finished" >> "$LOG"
