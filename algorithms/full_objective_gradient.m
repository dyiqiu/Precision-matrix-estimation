function [objf,gradnorm,Gdata,Cinv] = full_objective_gradient(C,A,Gamma,S,reg)

    if ~isempty(reg.lambda)
        lambda = reg.lambda;
    end
    
    [fdata,Gdata,Cinv] = data_objective_gradient(C,A,Gamma,S);
    
    L = chol(C,'lower');
    logdetC = 2*sum(log(diag(L)));

    switch lower(reg.name)
        
         case 'w/o'
            objf = fdata + reg.mu*trace(C) - reg.zeta*logdetC;
            Grad = Gdata + reg.mu*eye(size(C)) - reg.zeta*Cinv;  

         case 'fro'
            objf = fdata + 0.5 * lambda * norm(C,'fro')^2-reg.zeta*logdetC;
            Grad = Gdata + lambda * C-reg.zeta*Cinv; 
        
         case 'l1'
            objf = fdata + lambda * sum(sum(abs(C)))-reg.zeta*logdetC;
            
            Grad = Gdata;
            tol_zero = 1e-8;
            
            NZ = abs(C) > tol_zero;  % Penalized nonzero entries
            Z  = abs(C) <= tol_zero; % Penalized near-zero entries

            % Case 1: penalized nonzero entries
            Grad(NZ) = Gdata(NZ)+lambda*sign(C(NZ));

            % Case 2: penalized zero entries
            % If abs(Gdata) <= lambda, residual is zero.
            % Otherwise residual is Gdata - lambda*sign(Gdata).
            Grad(Z) = sign(Gdata(Z)).*max(abs(Gdata(Z)) - lambda, 0);
            %Grad = Gdata + lambda * sign(C)-reg.zeta*Cinv;

        case 'sqrt'
            delta = reg.delta;
            Z = sqrt(C.^2 + delta^2);
            objf = fdata + lambda * sum(sum(Z))-reg.zeta*logdetC;
            Grad = Gdata + lambda*(C./Z)-reg.zeta*Cinv;

        case 'cauchy'
            delta = reg.delta;
            Z = C.^2 + delta^2;
            objf = fdata + lambda * sum(sum(log(Z)))-reg.zeta*logdetC;
            Grad = Gdata + lambda*(2*C./Z)-reg.zeta*Cinv;
            
        case 'hardblock'
            objf = fdata + reg.mu*trace(C) -reg.zeta*logdetC;
            Grad = Gdata+reg.mu*eye(size(C))-reg.zeta*Cinv;
            Grad = proj_blockdiag(Grad,reg.blocks);
            
        case 'hardblock_fro'

            P = proj_blockdiag(C,reg.blocks);

            % If C is already block diagonal, this is just C.
            % But this makes the function robust.
            R = P;

            objf = fdata + 0.5 * reg.lambda * norm(R,'fro')^2-reg.zeta*logdetC;

            % Gradient is not used directly by Algorithm 1 for hard constraints,
            % but this is useful for diagnostics.
            Grad = Gdata + reg.lambda * R-reg.zeta*Cinv;
            Grad = proj_blockdiag(Grad,reg.blocks);
            
        case 'softblock'
            P = proj_blockdiag(C,reg.blocks);
            R = C - P;
            objf = fdata + 0.5 * lambda * norm(R,'fro')^2+reg.mu*trace(C)-reg.zeta*logdetC;
            Grad = Gdata + lambda * R+reg.mu*eye(size(C))-reg.zeta*Cinv;

        otherwise
            error('Unknown regularizer.');
    end

    Grad = (Grad+Grad')/2;
    gradnorm = norm(Grad,'fro');

end


