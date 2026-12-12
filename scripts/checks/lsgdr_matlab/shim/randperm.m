function p = randperm(n, k)
% Test shim: shadows MATLAB's randperm so the UNMODIFIED author files
% (LSLDG.m, LSLCG.m, LSGDR.m) consume pre-specified permutations.
% Used only by scripts/checks/check_lsgdr_matlab.py via run_lsgdr_fixed.m.
global RP_QUEUE RP_CALLS
RP_CALLS = RP_CALLS + 1;
if nargin < 2, k = n; end
p = double(RP_QUEUE{RP_CALLS}(:)');
assert(numel(p) == k && max(p) <= n && min(p) >= 1, 'randperm shim: bad queued permutation');
end
