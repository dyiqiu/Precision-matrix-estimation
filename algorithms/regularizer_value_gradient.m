function [g,G] = regularizer_value_gradient(C,reg)

    if ~isempty(reg.lambda)
        lambda = reg.lambda;
    end
    
    L = chol(C,'lower');
    logdetC = 2*sum(log(diag(L)));

    switch lower(reg.name)

         case 'fro'
            g = 0.5 * lambda * norm(C,'fro')^2-reg.zeta*logdetC;
            G = lambda * C-reg.zeta*inv_spd(C);       
        
         case 'l1'
            g = lambda * sum(sum(abs(C)))-reg.zeta*logdetC;
            G = lambda * sign(C)-reg.zeta*inv_spd(C);

        case 'sqrt'
            delta = reg.delta;
            Z = sqrt(C.^2 + delta^2);
            g = lambda * sum(sum(Z))-reg.zeta*logdetC;
            G = lambda*(C./Z)-reg.zeta*inv_spd(C);

        case 'cauchy'
            delta = reg.delta;
            Z = C.^2 + delta^2;
            g = lambda * sum(sum(log(Z)))-reg.zeta*logdetC;
            G = lambda*(2*C./Z)-reg.zeta*inv_spd(C);
            
        case 'hardblock'
            g = reg.mu*trace(C)-reg.zeta*logdetC;
            G = reg.mu*eye(size(C))-reg.zeta*inv_spd(C);
            G = proj_blockdiag(G,reg.blocks);
            
        case 'hardblock_fro'

            P = proj_blockdiag(C,reg.blocks);
            g = 0.5 * reg.lambda * norm(P,'fro')^2-reg.zeta*logdetC;

            G = proj_blockdiag(reg.lambda * C-reg.zeta*inv_spd(C));
            
        case 'softblock'
            P = proj_blockdiag(C,reg.blocks);
            R = C - P;
            g = 0.5 * lambda * norm(R,'fro')^2+reg.mu*trace(C)-reg.zeta*logdetC;
            G = lambda * R+reg.mu*eye(size(C))-reg.zeta*inv_spd(C);

        otherwise
            error('Unknown regularizer.');
    end

    G = (G+G')/2;

end


