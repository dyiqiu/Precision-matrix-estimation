%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%% Data objective and gradient
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

function [fdata,Gdata,Cinv] = data_objective_gradient(C,A,Gamma,S)

    %C = symmetrize(C);
    Cinv = inv_spd(C);

    M = A*Cinv*A' + Gamma;
    M = (M+M')/2;

    L = chol(M,'lower');
    logdetM = 2*sum(log(diag(L)));

    Minv = L'\(L\eye(size(M,1)));

    fdata = logdetM + trace(Minv*S);

    B = Minv - Minv*S*Minv;
    B = (B+B')/2;

    % Gradient wrt C:
    Gdata = - Cinv*A'*B*A*Cinv;
    Gdata = (Gdata+Gdata')/2;

end