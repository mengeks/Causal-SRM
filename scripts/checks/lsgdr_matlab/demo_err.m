function errs = demo_err(authordir, seeds, outfile)
% demo.m body (unchanged algorithm, original randperm) repeated over rng seeds.
addpath(authordir);
assert(contains(which('randperm'), 'built-in'), 'expected the built-in randperm');
errs = zeros(1, numel(seeds));
for i = 1:numel(seeds)
    rng(seeds(i));
    n=300; dx=10; dz=2;
    X = randn(dx, n);
    Y = zeros(1,n);
    Y = Y+X(1,:).^2+X(2,:).^2;
    Y = Y+0.3*randn(1,n);
    B_true = zeros(dx, dz); B_true(1,1) = 1; B_true(2,2)=1;
    B = LSGDR(Y,X,dz);
    errs(i) = norm(B*B'-B_true*B_true','fro');
end
save(outfile, 'errs', 'seeds', '-v7');
end
