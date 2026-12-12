function run_lsgdr_fixed(infile, outfile, authordir)
% Run the original LSGDR MATLAB code on (Y, X) with randperm replaced by the
% permutations stored in infile (1-based). Author files are not modified:
% the shim shim/randperm.m is put first on the path.
addpath(authordir);
addpath(fullfile(fileparts(mfilename('fullpath')), 'shim'));   % shim first on the path
assert(contains(which('randperm'), 'lsgdr_matlab'), 'randperm shim not active');
global RP_QUEUE RP_CALLS
S = load(infile);
full_queue = {S.ldg_cind, S.ldg_cv_perm, S.lcg_cind_x, S.lcg_cind_y, S.lcg_cv_perm};

% (1) LSGDR exactly as demo.m calls it
RP_QUEUE = full_queue; RP_CALLS = 0;
B = LSGDR(S.Y, S.X, S.dz);
calls_lsgdr = RP_CALLS;

% (2) LSLCG outputs (same randperm stream, so same fit as inside LSGDR)
RP_QUEUE = full_queue; RP_CALLS = 0;
[g, alpha, Cx, Cy, sigma, lambda, op] = LSLCG(S.Y, S.X);
calls_lslcg = RP_CALLS;

% (3) LSLDG with the op LSLCG passes to it (LSLCG's grids)
RP_QUEUE = full_queue(1:2); RP_CALLS = 0;
op_ldg = struct('bnum', op.bnum, 'sigma_list', op.sigma_list, ...
                'lambda_list', op.lambda_list, 'cvfold', op.cvfold);
[gL, theta, C, sigmaL, lambdaL] = LSLDG(S.X, op_ldg);
calls_lsldg = RP_CALLS;

MedY = MedianDiff(S.Y); MedX = MedianDiffDim(S.X);
save(outfile, 'B', 'g', 'alpha', 'sigma', 'lambda', 'gL', 'theta', 'sigmaL', ...
     'lambdaL', 'MedY', 'MedX', 'calls_lsgdr', 'calls_lslcg', 'calls_lsldg', '-v7');
end
