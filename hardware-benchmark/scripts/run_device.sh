#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
[[ $(uname -s) == Linux && $(uname -m) == aarch64 ]] || { echo 'Requires the physical Linux ARM64 board'; exit 2; }
[[ ! -e output_bench ]] || { echo 'Preserve existing outputs; deploy to a fresh directory'; exit 2; }
collect_results() {
 local rc=$?
 trap - EXIT
 printf '%s\n' "$rc" > inference_exit_code.txt
 local names=()
 for name in output_bench profile_htp.csv profile_htp.txt inference_htp.log device_preflight.log checksum_verification.log command.txt htp_evidence_check.txt executed_inputs.sha256 inference_exit_code.txt; do
  [[ ! -e "$name" ]] || names+=("$name")
 done
 tar -czf device_results.tar.gz "${names[@]}"
 sha256sum device_results.tar.gz > device_results.tar.gz.sha256
 exit "$rc"
}
trap collect_results EXIT
sha256sum -c SHA256SUMS > checksum_verification.log
export ADSP_LIBRARY_PATH="$PWD/dsp_lib;/usr/lib/rfsa/adsp;/usr/lib/dsp;/dsp"
export LD_LIBRARY_PATH="$PWD/qairt_lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
chmod +x qnn-net-run qnn-profile-viewer
{
 date -u; uname -a
 for f in /sys/devices/soc0/{soc_id,machine,family} /proc/device-tree/model; do
  if [[ -r "$f" ]]; then echo "DEVICE_ID $f"; tr -d '\000' < "$f"; echo; fi
 done
 echo 'SYSTEM LIBRARIES'; ldconfig -p | grep -E 'cdsprpc|adsprpc|libc\+\+|libstdc\+\+' || true
 echo 'DSP DEVICES'; ls -l /dev/*fastrpc* /dev/*adsprpc* 2>/dev/null || true
 echo 'RUNTIME DEPENDENCIES'
 for f in qnn-net-run qnn-profile-viewer qairt_lib/libQnnHtp.so qairt_lib/libQnnHtpV68Stub.so; do
  echo "DEPENDENCIES $f"; ldd "$f"
 done
} > device_preflight.log 2>&1
if grep -q 'not found' device_preflight.log; then cat device_preflight.log; echo 'Resolve missing board libraries before inference'; exit 3; fi
./qnn-net-run --help > qnn_net_run_help.txt 2>&1 || true
./qnn-profile-viewer --help > qnn_profile_viewer_help.txt 2>&1 || true
printf '%s\n' './qnn-net-run --retrieve_context resnet18_htp_ctx.bin --backend "$PWD/qairt_lib/libQnnHtp.so" --input_list eval_list.txt --output_dir output_bench --perf_profile burst --num_inferences 100 --profiling_level basic --log_level verbose' > command.txt
./qnn-net-run \
 --retrieve_context resnet18_htp_ctx.bin \
 --backend "$PWD/qairt_lib/libQnnHtp.so" \
 --input_list eval_list.txt --output_dir output_bench \
 --perf_profile burst --num_inferences 100 --profiling_level basic --log_level verbose \
 > inference_htp.log 2>&1
./qnn-profile-viewer --input_log output_bench/qnn-profiling-data.log --output profile_htp.csv > profile_htp.txt 2>&1
[[ $(find output_bench -maxdepth 1 -type d -name 'Result_*' | wc -l) -eq 100 ]]
find output_bench -type f -name '*.raw' -exec sh -c 'for f do test "$(wc -c < "$f")" -eq 40 || exit 1; done' sh {} +
# Success alone does not verify HTP acceleration. Require actual accelerator profile events.
if grep -Eiq 'Accelerator.*[Ee]xecute|[Hh][Tt][Pp].*[Ee]xecute' profile_htp.txt profile_htp.csv; then
 echo 'Accelerator events found; inspect profile timing values and backend logs.' > htp_evidence_check.txt
else
 echo 'HTP accelerator event evidence unresolved; inspect logs before claiming acceleration.' > htp_evidence_check.txt
fi
sha256sum resnet18_htp_ctx.bin eval_list.txt eval_labels.npy > executed_inputs.sha256
find eval_raw -type f -name '*.raw' -print0 | sort -z | xargs -0 sha256sum >> executed_inputs.sha256
echo 'Physical execution finished. Return device_results.tar.gz and its checksum to the Lab 4 run directory.'
