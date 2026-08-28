%% 
% Empirical Bayes prior precision learning for 1D deblurring.
%
% Objective:
%
%   F(C) = logdet(A*C^{-1}*A' + Gamma)
%        + tr((A*C^{-1}*A' + Gamma)^{-1}*S)
%        + g(C),
%
% where C is the prior precision matrix.
%
% Implements:
%   Algorithm 1: MM with exact/inner solution of
%       min_C tr(N_k C) - logdet(C) + g(C)
%
%   Algorithm 2: Bregman proximal-gradient MM for smooth g.
%
% Regularizers:
%   1) l1:       g(C) = lambda * ||C||_1
%   2) Frobenius:g(C) = lambda/2 * ||C||_F^2
%   3) sqrt:     g(C) = lambda * sum sqrt(C_ij^2 + delta^2)
%   4) Cauchy:   g(C) = lambda * sum log(C_ij^2 + delta^2)

clear; close all;
rng('default');

%% Problem setup

n = 64;          % signal dimension         
m = 300;         % number of training samples
mtest = 100;     % number of test samples

% % TEST EXAMPLE 1: True sparse precision: 1D GMRF / Matérn-type precision
% alpha = 2;
% beta = 1.0;
% 
% e = ones(n,1);
% L1d = spdiags([-e 2*e -e], -1:1, n, n);
% L1d(1,1) = 1;
% L1d(n,n) = 1;
% 
% Ctrue = full(alpha*speye(n) + beta*L1d);
% Gtrue = inv(Ctrue);

% TEST EXAMPLE 2: True sparse precision: random sparse off diagonal 
alpha = 0.05;    % ~10% off diagonal non-zero elements
C = tril(randn(n).*(rand(n)<alpha),-1);
Ctrue = (C+C')/2 + 4*eye(n);    % true precision
Gtrue = inv(Ctrue);             % true covariance

% 1D Gaussian blur operator
blur_sz = 9;
psf = fspecial('gaussian',[blur_sz,1],1);
col = zeros(n,1);
col(1:ceil(blur_sz/2)) = psf(ceil(blur_sz/2):end);
A = toeplitz(col);
% % for symmetric boundary condition
% h = psf(ceil(blur_sz/2):end);
% mm = length(h)-1;
% col = [h; zeros(n-mm-1,1)];
% T = toeplitz(col);
% 
% % Hankel correction for left boundary
% cH = [h(2:end); zeros(n-mm,1)];
% H1 = hankel(cH,[cH(1); zeros(n-1,1)]);
% 
% % Hankel correction for right boundary
% H2 = rot90(H1,2);
% A = A + H1 + H2;

% randomly remove 10% measurements
idx_del = rand(n,1)>0.88;
A(idx_del,:) = [];
p = size(A,1);      % measurement dimension

% Generate training data
X = chol(Gtrue,'lower') * randn(n,m);
AX = A*X;

snr_db = 25;
signal_power = mean(AX(:).^2);
sigma2 = signal_power / 10^(snr_db/10);

Gamma = sigma2 * eye(p);

Y = AX + sqrt(sigma2)*randn(p,m);
S = (Y*Y')/m;

% Test data
Xtest = chol(Gtrue,'lower') * randn(n,mtest);
Ytest = A*Xtest + sqrt(sigma2)*randn(p,mtest);

%% Initial value

C0 = eye(n);


%% Regularization parameters

reg_zeta = 1e-6;

mu_wo = 1e-6;
lambda_fro = 5e-3;
lambda_l1 = 1e-2;
lambda_sqrt = 1e-2;
lambda_cauchy = 4e-3;

delta_sqrt = 5e-3;
delta_cauchy = 2e-2;

%%
%% First run with high accuracy for obtaining asymptotic solution
%%
%% Options

opts.maxit = 10000;
opts.tol = 1e-8;
opts.verbose = false;

%% Run Algorithm 1


fprintf('\n========================================\n');
fprintf('Algorithm 1 without regularizer\n');
fprintf('========================================\n');

reg_wo = make_regularizer('w/o', [], reg_zeta, [], mu_wo);
[Ctrue_wo, hist_alg1_wo] = eb_algorithm1(C0,A,Gamma,S,reg_wo,Ctrue,opts);


fprintf('\n========================================\n');
fprintf('Algorithm 1 with Frobenius regularizer\n');
fprintf('========================================\n');

reg_fro = make_regularizer('fro', lambda_fro, reg_zeta, [],[]);
[Ctrue_fro, hist_alg1_fro] = eb_algorithm1(C0,A,Gamma,S,reg_fro,Ctrue,opts);



fprintf('\n========================================\n');
fprintf('Algorithm 1 with l1 regularizer\n');
fprintf('========================================\n');

reg_l1 = make_regularizer('l1', lambda_l1, reg_zeta, [],[]);
[Ctrue_l1, hist_alg1_l1] = eb_algorithm1(C0,A,Gamma,S,reg_l1,Ctrue,opts);

%% Run Algorithm 2

fprintf('\n========================================\n');
fprintf('Algorithm 2 with sqrt regularizer\n');
fprintf('========================================\n');

reg_sqrt = make_regularizer('sqrt', lambda_sqrt, reg_zeta, delta_sqrt,[]);
[Ctrue_sqrt, hist_alg2_sqrt] = eb_algorithm2(C0,A,Gamma,S,reg_sqrt,Ctrue,opts);

%%

fprintf('\n========================================\n');
fprintf('Algorithm 2 with Cauchy regularizer\n');
fprintf('========================================\n');

reg_cauchy = make_regularizer('cauchy', lambda_cauchy, reg_zeta, delta_cauchy,[]);
[Ctrue_cauchy, hist_alg2_cauchy] = eb_algorithm2(C0,A,Gamma,S,reg_cauchy,Ctrue,opts);

%%
%% Second run for comparing with asymptotic solution
%%
%% Options

opts.maxit = 2000;
opts.tol = 1e-4;
opts.verbose = false;

%% Run Algorithm 1


fprintf('\n========================================\n');
fprintf('Algorithm 1 without regularizer\n');
fprintf('========================================\n');

reg_wo = make_regularizer('w/o', [], reg_zeta, [], mu_wo);
[C_alg1_wo, hist_alg1_wo] = eb_algorithm1(C0,A,Gamma,S,reg_wo,Ctrue_wo,opts);


fprintf('\n========================================\n');
fprintf('Algorithm 1 with Frobenius regularizer\n');
fprintf('========================================\n');

reg_fro = make_regularizer('fro', lambda_fro, reg_zeta, [],[]);
[C_alg1_fro, hist_alg1_fro] = eb_algorithm1(C0,A,Gamma,S,reg_fro,Ctrue_fro,opts);



fprintf('\n========================================\n');
fprintf('Algorithm 1 with l1 regularizer\n');
fprintf('========================================\n');

reg_l1 = make_regularizer('l1', lambda_l1, reg_zeta, [],[]);
[C_alg1_l1, hist_alg1_l1] = eb_algorithm1(C0,A,Gamma,S,reg_l1,Ctrue_l1,opts);

%% Run Algorithm 2

fprintf('\n========================================\n');
fprintf('Algorithm 2 with sqrt regularizer\n');
fprintf('========================================\n');

reg_sqrt = make_regularizer('sqrt', lambda_sqrt, reg_zeta, delta_sqrt,[]);
[C_alg2_sqrt, hist_alg2_sqrt] = eb_algorithm2(C0,A,Gamma,S,reg_sqrt,Ctrue_sqrt,opts);

%%

fprintf('\n========================================\n');
fprintf('Algorithm 2 with Cauchy regularizer\n');
fprintf('========================================\n');

reg_cauchy = make_regularizer('cauchy', lambda_cauchy, reg_zeta, delta_cauchy,[]);
[C_alg2_cauchy, hist_alg2_cauchy] = eb_algorithm2(C0,A,Gamma,S,reg_cauchy,Ctrue_cauchy,opts);

%% Collect results

methods = {
    'Alg1-w/o',    C_alg1_wo,    hist_alg1_wo,      Ctrue_wo,       reg_wo
    'Alg1-Fro',    C_alg1_fro,    hist_alg1_fro,    Ctrue_fro,      reg_fro
    'Alg1-l1',     C_alg1_l1,     hist_alg1_l1,     Ctrue_l1,       reg_l1
    'Alg2-sqrt',   C_alg2_sqrt,   hist_alg2_sqrt,   Ctrue_sqrt,     reg_sqrt
    'Alg2-Cauchy', C_alg2_cauchy, hist_alg2_cauchy, Ctrue_cauchy,   reg_cauchy
};

fprintf('\n\nSummary:\n');
fprintf('%15s | %10s | %10s | %10s  | %10s\n', ...
    'method','errC','errG','errX','sparsity');
fprintf('%s\n',repmat('-',1,68));

for k = 1:size(methods,1)
    name = methods{k,1};
    Chat = methods{k,2};
    Ghat = inv(Chat);

    errC = norm(Chat-Ctrue,'fro') / norm(Ctrue,'fro');
    errG = norm(Ghat-Gtrue,'fro') / norm(Gtrue,'fro');

    Xrec = posterior_mean(Ytest,A,Ghat,sigma2);
    errX_all = vecnorm(Xrec-Xtest,2,1) ./ vecnorm(Xtest,2,1);
    errX_mean = mean(errX_all);
    errX_std = std(errX_all);
    

    offmask = ones(n,n)-eye(n);
    sparsity = sum(abs(Chat(offmask==1)) < 1e-3) / nnz(offmask);

    fprintf('%15s | %10.3e | %10.3e | %9.3e ± %-9.3e | %9.2f%%\n', ...
        name, errC, errG, errX_mean, errX_std, 100*sparsity);
end

%% Plot objective decay

figure;
hold on;
for k = 1:size(methods,1)
    name = methods{k,1};
    hist = methods{k,3};
    fvals = hist.obj;
    %plot(log10(fvals(1:end-1)-fvals(end)), 'LineWidth', 2);
    fend = full_objective_gradient(methods{k,4},A,Gamma,S,methods{k,5});
    semilogy(fvals-fend, 'LineWidth', 2);
end
legend(methods(:,1),'Location','best');
xlabel('Iteration');
ylabel('$F(C^k)-F(\widehat{C})$','Interpreter', 'latex');
title('Objective decrease');
grid on;

%% Plot convergence of C

figure;
hold on;
for k = 1:size(methods,1)
    name = methods{k,1};
    hist = methods{k,3};
    fvals = hist.relerr;
    %plot(log10(fvals(1:end-1)-fvals(end)), 'LineWidth', 2);
    semilogy(fvals(1:end), 'LineWidth', 2);
end
legend(methods(:,1),'Location','best');
xlabel('Iteration');
ylabel('$\|C^k-\widehat{C}\|_F/\|\widehat{C}\|_\mathrm{F}$','Interpreter', 'latex');
title('Relative error');
grid on;


%% Plot reconstructed precision matrices

% all_vals = [Ctrue(:); C_alg1_fro(:); C_alg1_l1(:); C_alg2_sqrt(:); C_alg2_cauchy(:)];
% maxabs = max(abs(all_vals));
% clim_vals = [-maxabs, maxabs];

figure;
tiledlayout(2,3,'Padding','compact','TileSpacing','compact');

nexttile;
imagesc(Ctrue);
axis image;
colorbar;
clim_vals = caxis;
title('True C');

for k = 1:size(methods,1)
    nexttile;
    imagesc(methods{k,2});
    axis image;
    colorbar;
    caxis(clim_vals);
    title(methods{k,1});
end

colormap(jet);
%% Plot one posterior reconstruction

idx = 1;

figure;
plot(1:n,Xtest(:,idx),'k-','LineWidth',2); hold on;
if p == n
    plot(1:p,Ytest(:,idx),'rx','LineWidth',1.5);
else
    Yfull = nan(n,1);
    Yfull(idx_del==0) = Ytest(:,idx);
    plot(1:n,Yfull,'rx','LineWidth',1.5);
end

for k = 1:size(methods,1)
    Chat = methods{k,2};
    Ghat = inv(Chat);
    xrec = posterior_mean(Ytest(:,idx),A,Ghat,sigma2);
    plot(1:n,xrec,'LineWidth',1.4);
end

legend(['true y','blurred/noisy x',methods(:,1)'],'Location','best');
xlabel('t');
ylabel('y(t)');
axis([1,n,-1.5,1.5]);
title('Posterior reconstruction');
grid on;


%% Plot gradient norm

figure;
hold on;

for k = 1:size(methods,1)
    name = methods{k,1};
    hist = methods{k,3};

    if isfield(hist,'gradnorm')
        semilogy(hist.gradnorm, 'LineWidth', 2);
        %plot(log10(hist.gradnorm), 'LineWidth', 2);
    end
end

legend(methods(:,1),'Location','best');
xlabel('Iteration');
ylabel('$\|\nabla F(C^k)\|_\mathrm{F}$','Interpreter', 'latex');
title('Convergence of gradient / subgradient');
grid on;





%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%% Regularizers
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

function reg = make_regularizer(name,lambda,zeta,delta,mu)

    reg.name = name;
    reg.lambda = lambda;
    reg.delta = delta;
    reg.zeta = zeta;
    reg.mu = mu;

end



%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%% Matrix utilities
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%


function Xrec = posterior_mean(Y,A,Gamma_prior,sigma2)

    M = A*Gamma_prior*A' + sigma2*eye(size(A,1));
    M = (M+M')/2;
    Xrec = Gamma_prior*A'*(M\Y);

end

