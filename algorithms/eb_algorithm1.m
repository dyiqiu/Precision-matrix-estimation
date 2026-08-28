%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%% Algorithm 1
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

function [C,hist] = eb_algorithm1(C0,A,Gamma,S,reg,Ctrue,opts)

    C = (C0+C0')/2;
    [~,Gdata,Cinv] = data_objective_gradient(C,A,Gamma,S);

    hist.obj = zeros(opts.maxit,1);
    hist.relerr = zeros(opts.maxit,1);
    hist.relchg = zeros(opts.maxit,1);
    hist.gradnorm = zeros(opts.maxit,1);  
    
    Ctrue_fro = norm(Ctrue,'fro');
    
    alpha_logdet = 1+reg.zeta;

    for k = 1:opts.maxit
        
        N = Gdata + Cinv;

        switch lower(reg.name)

            case 'w/o'
                Cnew = alpha_logdet*inv_spd(N+reg.mu*eye(size(C)));

            case 'fro'
               [Q,D] = eig(N);
               d = diag(D);
               c = (sqrt(d.^2 + 4*reg.lambda*alpha_logdet) - d)/(2*reg.lambda);
               Cnew = Q*diag(c)*Q';
               Cnew = (Cnew+Cnew')/2;
                
            case 'l1'
                Cnew = solve_glasso_subproblem_admm(N,reg);
                
            case 'hardblock'
                Cnew = zeros(size(N));
                tmp = reg.mu*eye(size(N));
                for b = 1:numel(reg.blocks)
                    ind = reg.blocks{b};
                    Nbb = (N(ind,ind)+N(ind,ind)')/2+tmp(ind,ind);
                    Cnew(ind,ind) = alpha_logdet*inv_spd(Nbb);
                end
                Cnew = (Cnew+Cnew')/2;
                
            case 'hardblock_fro'

                lambda = reg.lambda;
                Cnew = zeros(size(N));
                for b = 1:numel(reg.blocks)
                    ind = reg.blocks{b};
                    Nbb = (N(ind,ind)+N(ind,ind)')/2;
                    if lambda > 0
                        [Q,D] = eig(Nbb);
                        d = diag(D);
                        c = (sqrt(d.^2 + 4*reg.lambda*alpha_logdet) - d)/(2*reg.lambda);
                        Cnew(ind,ind) = Q*diag(c)*Q';
                    else
                        Cnew(ind,ind) = alpha_logdet*inv_spd(Nbb);
                    end
                end
                Cnew = (Cnew+Cnew')/2;
                

            otherwise
                error(['Algorithm 1 implementation here supports l1 and fro. ', ...
                       'Use Algorithm 2 for smooth sqrt/Cauchy regularizers.']);
        end

        %[fdata,Gdata,Cinv] = data_objective_gradient(Cnew,A,Gamma,S);
        [hist.obj(k),hist.gradnorm(k),Gdata,Cinv] = full_objective_gradient(Cnew,A,Gamma,S,reg);
        hist.relerr(k) = norm(Cnew-Ctrue,'fro')/Ctrue_fro;
        hist.relchg(k) = norm(Cnew-C,'fro')/ norm(C,'fro');
        %hist.gradnorm(k) = objective_gradient(Gdata,Cnew,reg);

        if opts.verbose
            fprintf('Alg1 iter %4d: obj = %.8e, relchg = %.3e, gradres = %.3e\n', ...        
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