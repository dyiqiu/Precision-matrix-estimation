%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%% Algorithm 2
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

function [C,hist] = eb_algorithm2(C0,A,Gamma,S,reg,Ctrue,opts)

    C = (C0+C0)/2;
    [~,Gdata,Cinv] = data_objective_gradient(C,A,Gamma,S);
    
    rho = lipschitz_constant_gradient_g(reg);

    if rho <= 0
        error('Algorithm 2 requires a positive Lipschitz constant phi.');
    end
    
    hist.obj = zeros(opts.maxit,1);
    hist.relerr = zeros(opts.maxit,1);
    hist.relchg = zeros(opts.maxit,1);
    hist.gradnorm = zeros(opts.maxit,1);
    
    Ctrue_fro = norm(Ctrue,'fro');
    
    alpha_logdet = 1+reg.zeta;

    for k = 1:opts.maxit

        N = Gdata + Cinv;

        [~,Gg] = regularizer_value_gradient(C,reg);

        % Algorithm 2 curvature majorization
        Ntilde = N + Gg - rho*C;
        Ntilde = (Ntilde+Ntilde')/2;

        % Closed-form update:
        % Cnew = (sqrt(Ntilde^2 + 4 phi I) - Ntilde)/(2 phi)
        [Q,D] = eig(Ntilde);
        d = diag(D);
        c = (sqrt(d.^2 + 4*rho*alpha_logdet) - d)/(2*rho);
        Cnew = Q*diag(c)*Q';
        Cnew = (Cnew+Cnew')/2;
        
        %[fdata,Gdata,Cinv] = data_objective_gradient(Cnew,A,Gamma,S);
        %hist.obj(k) = fdata+regularizer_value_gradient(Cnew,reg);
        [hist.obj(k),hist.gradnorm(k),Gdata,Cinv] = full_objective_gradient(Cnew,A,Gamma,S,reg);
        hist.relerr(k) = norm(Cnew-Ctrue,'fro')/Ctrue_fro;        
        hist.relchg(k) = norm(Cnew-C,'fro') / norm(C,'fro');
        %hist.gradnorm(k) = objective_gradient(Gdata,Cnew,reg);

        if opts.verbose    
            fprintf('Alg2 iter %4d: obj = %.8e, relchg = %.3e, gradres = %.3e\n', ...        
                k,hist.obj(k),hist.relchg(k),hist.gradnorm(k));
        end

        if hist.relchg(k) < opts.tol
            hist.obj = hist.obj(1:k);
            hist.relerr = hist.relerr(1:k);
            hist.relchg = hist.relchg(1:k);
            hist.gradnorm = hist.gradnorm(1:k);
            C = Cnew;
            return;
        end

        C = Cnew;
    end

end

function rho = lipschitz_constant_gradient_g(reg)

    lambda = reg.lambda;

    switch lower(reg.name)

        case 'sqrt'
            % g = lambda sum sqrt(C_ij^2 + delta^2)
            rho = lambda / reg.delta;

        case 'cauchy'
            % g = lambda sum log(C_ij^2 + delta^2)
            rho = 2*lambda / reg.delta^2;
            
        case 'softblock'
            rho = lambda;

        otherwise
            error('Algorithm 2 requires smooth g: sqrt or cauchy.');
    end

end