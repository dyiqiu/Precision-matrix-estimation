%% demo_1d_deblur_matern_block_prior.m
% 1D deblurring empirical Bayes test problem
% with block-diagonal Matérn-type precision prior.
%
% Tests:
%   1) Frobenius regularizer, g = rho/2 |C|^2_F
%   2) Hard block-diagonal constraint, g = indicator_D
%   3) Soft block-diagonal regularizer, g = rho/2 d_D(C)^2
%

clear; close all;
rng('default');

%% Problem size

n = 64;          % signal dimension
m = 300;          % number of training samples
mtest = 100;      % number of test samples

q = 4;            % number of blocks
blockSize = n/q;

if mod(n,q) ~= 0
    error('n must be divisible by q.');
end

blocks = make_blocks(n,q);

%% Construct true block-diagonal Matérn-type precision

% Each block has a different smoothness / correlation strength.
alpha_list = [0.4, 0.4, 0.6, 0.3];
beta_list  = [0.4, 1.2, 0.7, 1.8];

Ctrue = zeros(n,n);

for b = 1:q
    ind = blocks{b};
    nb = numel(ind);

    Lb = laplacian_1d_zero(nb);

    Cb = alpha_list(b)*eye(nb) + beta_list(b)*Lb;

    Ctrue(ind,ind) = Cb;
end

Ctrue = 0.5*(Ctrue+Ctrue');

Gtrue = inv(Ctrue);

%% Build 1D deblurring operator

blur_sz = 9;
psf = fspecial('gaussian',[blur_sz,1],1);
h = psf(ceil(blur_sz/2):end);
mm = length(h)-1;
col = [h; zeros(n-mm-1,1)];
A = toeplitz(col);

% % for symmetric boundary condition
% % Hankel correction for left boundary
% cH = [h(2:end); zeros(n-mm,1)];
% H1 = hankel(cH,[cH(1); zeros(n-1,1)]);
% 
% % Hankel correction for right boundary
% H2 = rot90(H1,2);
% A = A + H1 + H2;

%% Generate training data

X = chol(Gtrue,'lower') * randn(n,m);
AX = A*X;

snr_db = 25;
signal_power = mean(AX(:).^2);
sigma2 = signal_power / 10^(snr_db/10);

Gamma = sigma2 * eye(n);

Y = AX + sqrt(sigma2)*randn(n,m);
S = (Y*Y')/m;

%% Generate test data

Xtest = chol(Gtrue,'lower') * randn(n,mtest);
Ytest = A*Xtest + sqrt(sigma2)*randn(n,mtest);

%% Initialization

C0 = eye(n);

%% Parameters


zeta = 1e-6;
mu = 1e-6;

%%
%% First run with high accuracy for obtaining asymptotic solution
%%
%% Options

opts.maxit = 10000;
opts.tol = 1e-8;
opts.verbose = false;


%% Run hard block-diagonal Algorithm 1

fprintf('\n========================================\n');
fprintf('Hard block-diagonal constraint\n');
fprintf('========================================\n');

reg_hard_block.name = 'hardblock';
reg_hard_block.lambda = [];
reg_hard_block.blocks = blocks;
reg_hard_block.zeta = zeta;
reg_hard_block.mu = mu;

[Ctrue_hard, hist_hard] = eb_algorithm1(C0,A,Gamma,S,reg_hard_block,Ctrue,opts);

fprintf('\n========================================\n');
fprintf('Hard block-diagonal constraint with Frobenius\n');
fprintf('========================================\n');

lambda_block_fro = 1e-3;

reg_hard_block_fro.name = 'hardblock_fro';
reg_hard_block_fro.blocks = blocks;
reg_hard_block_fro.lambda = lambda_block_fro;
reg_hard_block_fro.zeta = zeta;

[Ctrue_hard_fro, hist_hard_fro] = eb_algorithm1(C0,A,Gamma,S,reg_hard_block_fro,Ctrue,opts);


%% Run soft block-diagonal Algorithm 2

fprintf('\n========================================\n');
fprintf('Soft block-diagonal regularizer with Algorithm 2\n');
fprintf('========================================\n');

lambda_block = 10;

reg_soft_block.name = 'softblock';
reg_soft_block.lambda = lambda_block;
reg_soft_block.blocks = blocks;
reg_soft_block.zeta = zeta;
reg_soft_block.mu = mu;

% This assumes your eb_algorithm2 accepts reg and calls:
%   regularizer_value_gradient(C,reg)
%   lipschitz_constant_gradient_g(reg)
%
% Add the softblock cases shown below if not already present.
[Ctrue_soft, hist_soft] = eb_algorithm2(C0,A,Gamma,S,reg_soft_block,Ctrue,opts);


%% Baseline: unregularized MM update

fprintf('\n========================================\n');
fprintf('Algorithm 1 with Frobenius regularizer as baseline\n');
fprintf('========================================\n');

reg_fro.name = 'fro';
reg_fro.lambda = 5e-3;
reg_fro.zeta = zeta;

[Ctrue_fro, hist_alg1_fro] = eb_algorithm1(C0,A,Gamma,S,reg_fro,Ctrue,opts);



%%
%% Second run for comparing with asymptotic solution
%%
%% Options

opts.maxit = 2000;
opts.tol = 1e-4;
opts.verbose = false;



fprintf('\n========================================\n');
fprintf('Hard block-diagonal constraint\n');
fprintf('========================================\n');

[C_hard, hist_hard] = eb_algorithm1(C0,A,Gamma,S,reg_hard_block,Ctrue_hard,opts);

fprintf('\n========================================\n');
fprintf('Hard block-diagonal constraint with Frobenius\n');
fprintf('========================================\n');

[C_hard_fro, hist_hard_fro] = eb_algorithm1(C0,A,Gamma,S,reg_hard_block_fro,Ctrue_hard_fro,opts);


fprintf('\n========================================\n');
fprintf('Soft block-diagonal regularizer with Algorithm 2\n');
fprintf('========================================\n');

[C_soft, hist_soft] = eb_algorithm2(C0,A,Gamma,S,reg_soft_block,Ctrue_soft,opts);


fprintf('\n========================================\n');
fprintf('Algorithm 1 with Frobenius regularizer as baseline\n');
fprintf('========================================\n');

[C_alg1_fro, hist_alg1_fro] = eb_algorithm1(C0,A,Gamma,S,reg_fro,Ctrue_fro,opts);


%% Evaluate results

methods = {
    'True',          Ctrue,   [], [],   []
    'Alg1_Fro', C_alg1_fro, hist_alg1_fro, Ctrue_fro, reg_fro
    'Hard block',    C_hard,  hist_hard, Ctrue_hard, reg_hard_block
    'Hard block Fro',    C_hard_fro,  hist_hard_fro, Ctrue_hard_fro, reg_hard_block_fro
    'Soft block',    C_soft,  hist_soft, Ctrue_soft, reg_soft_block
};

fprintf('\n\nSummary:\n');
fprintf('%16s | %10s | %10s | %10s | %10s\n', ...
    'method','errC','errG','errX','blockErr');
fprintf('%s\n',repmat('-',1,75));

for k = 2:size(methods,1)

    name = methods{k,1};
    Chat = methods{k,2};
    Ghat = inv(Chat);

    errC = norm(Chat-Ctrue,'fro') / norm(Ctrue,'fro');
    errG = norm(Ghat-Gtrue,'fro') / norm(Gtrue,'fro');

    Xrec = posterior_mean(Ytest,A,Ghat,sigma2);
    errX_all = vecnorm(Xrec-Xtest,2,1) ./ vecnorm(Xtest,2,1);
    errX_mean = mean(errX_all);
    errX_std = std(errX_all);
    
    blockErr = norm(Chat - proj_blockdiag(Chat,blocks),'fro') / norm(Chat,'fro');

    fprintf('%16s | %10.3e | %10.3e | %9.3e ± %-9.3e | %10.3e\n', ...
        name, errC, errG, errX_mean, errX_std, blockErr);

end

%% Plot objective histories

figure;
hold on;
for k = 2:size(methods,1)
    name = methods{k,1};
    hist = methods{k,3};
    fvals = hist.obj;
    %plot(log10(fvals(1:end-1)-fvals(end)), 'LineWidth', 2);
    fend = full_objective_gradient(methods{k,4},A,Gamma,S,methods{k,5});
    semilogy(fvals-fend, 'LineWidth', 2);
end

% fvals = hist_alg1_fro.obj;
% fend = full_objective_gradient(methods{k,4},A,Gamma,S,methods{k,5});
% semilogy(fvals(1:end-1)-fvals(end),'LineWidth',2);
% 
% fvals = hist_hard.obj;
% semilogy(fvals(1:end-1)-fvals(end),'LineWidth',2);
% 
% fvals = hist_hard_fro.obj;
% semilogy(fvals(1:end-1)-fvals(end),'LineWidth',2);
% 
% fvals = hist_soft.obj;
% semilogy(fvals(1:end-1)-fvals(end),'LineWidth',2);


legend('Alg1-Fro','Alg1-Hard-block','Alg1-Hard-block-Fro','Alg2-Soft-block','Location','best');
xlabel('k');
ylabel('$F(C^k)-F(\widehat{C})$','Interpreter', 'latex');
title('Objective decrease');
grid on;


%% Plot convergence of C

figure;
hold on;
for k = 2:size(methods,1)
    name = methods{k,1};
    hist = methods{k,3};
    fvals = hist.relerr;
    %plot(log10(fvals(1:end-1)-fvals(end)), 'LineWidth', 2);
    semilogy(fvals(1:end), 'LineWidth', 2);
end
legend('Alg1-Fro','Alg1-Hard-block','Alg1-Hard-block-Fro','Alg2-Soft-block','Location','best');
xlabel('k');
ylabel('$\|C^k-\widehat{C}\|_{\mathrm{F}}/\|\widehat{C}\|_{\mathrm{F}}$','Interpreter', 'latex');
title('Relative error');
grid on;

%% Plot graident/subgradient 

figure;
hold on;

semilogy(hist_alg1_fro.gradnorm,'LineWidth',2);

semilogy(hist_hard.gradnorm,'LineWidth',2);

semilogy(hist_hard_fro.gradnorm,'LineWidth',2);

semilogy(hist_soft.gradnorm,'LineWidth',2);


legend('Alg1-Fro','Alg1-Hard-block','Alg1-Hard-block-Fro','Alg2-Soft-block','Location','best');
xlabel('k');
ylabel('$\|\nabla F(C^k)\|_{\mathrm{F}}$','Interpreter', 'latex');
title('Convergence of gradient / subgradient');
grid on;

%% Plot precision matrices with common color scaling

figure;
tiledlayout(2,3,'Padding','compact','TileSpacing','compact');

nexttile;
imagesc(Ctrue);
axis image;
colorbar;
clim_vals = caxis;
%set(gca,'ColorScale','log')
caxis(clim_vals);
title('True C');

nexttile;
imagesc(C_alg1_fro);
axis image;
colorbar;
%set(gca,'ColorScale','log')
caxis(clim_vals);
title('Alg1-Frobenius');

nexttile;
imagesc(C_hard);
axis image;
colorbar;
%set(gca,'ColorScale','log')
caxis(clim_vals);
title('Alg1-Hard block');

nexttile;
imagesc(C_hard_fro);
axis image;
colorbar;
%set(gca,'ColorScale','log')
caxis(clim_vals);
title('Alg1-Hard block Fro');

nexttile;
imagesc(C_soft);
axis image;
colorbar;
%set(gca,'ColorScale','log')
caxis(clim_vals);
title('Alg2-Soft block');

colormap(jet);

%% Plot one posterior reconstruction

idx = mtest;

figure;
plot(Xtest(:,idx),'k-','LineWidth',2); hold on;
plot(Ytest(:,idx),'rx','LineWidth',2);

xrec_fro = posterior_mean(Ytest(:,idx),A,inv(C_alg1_fro),sigma2);
xrec_hard  = posterior_mean(Ytest(:,idx),A,inv(C_hard),sigma2);
xrec_hard_fro  = posterior_mean(Ytest(:,idx),A,inv(C_hard_fro),sigma2);
xrec_soft  = posterior_mean(Ytest(:,idx),A,inv(C_soft),sigma2);

plot(xrec_fro,'LineWidth',1.4);
plot(xrec_hard,'LineWidth',1.4);
plot(xrec_hard_fro,'LineWidth',1.4);
plot(xrec_soft,'LineWidth',1.4);

legend('True y','blurred/noisy x','Alg1-Fro','Alg1-Hard-block','Alg1-Hard-block-Fro','Alg2-Soft-block','Location','best');


xlabel('t');
ylabel('y(t)');
axis([1,n,-2,2.5]);
title('Posterior reconstruction');
grid on;


%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%% Matrix utilities
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

function blocks = make_blocks(n,q)

    blockSize = n/q;
    blocks = cell(q,1);

    for b = 1:q
        first = (b-1)*blockSize + 1;
        last = b*blockSize;
        blocks{b} = first:last;
    end

end

function L = laplacian_1d_zero(n)

    e = ones(n,1);
    L = spdiags([-e 2*e -e], -1:1, n, n);

%    L(1,1) = 1;
%    L(n,n) = 1;

    L = full(L);

end

function Xrec = posterior_mean(Y,A,Gamma_prior,sigma2)

    M = A*Gamma_prior*A' + sigma2*eye(size(A,1));
    M = (M+M')/2;
    Xrec = Gamma_prior*A'*(M\Y);

end

