function C = solve_glasso_subproblem_admm(N,reg)

    % Solves:
    %   min_C tr(NC) - logdet(C) + lambda ||C||_1
    %
    % using ADMM splitting C = Z.
    %
    % C-update:
    %   min_C tr(NC) - logdet(C) + rho/2 ||C - Z + U||_F^2.
    %
    % If Q diag(d) Q' = rho*(Z-U) - N,
    % then eigenvalues of C are
    %   c_i = (d_i + sqrt(d_i^2 + 4 rho))/(2 rho).

    lambda = reg.lambda;
    alpha_logdet = 1+reg.zeta;
    n = size(N,1);


    rho = 1.0;
    maxit = 500;
    tol = 1e-6;

    C = eye(n);
    Z = C;
    U = zeros(n,n);

    for it = 1:maxit

        Zold = Z;

        H = rho*(Z-U) - N;
        H = (H+H')/2;

        [Q,D] = eig(H);
        d = diag(D);
        c = (d + sqrt(d.^2 + 4*rho*alpha_logdet))/(2*rho);
        C = Q*diag(c)*Q';
        C = (C+C')/2;

        V = C + U;

        % Soft threshold off-diagonal or all entries
        Z = sign(V).*max(abs(V)-lambda/rho,0);


        U = U + C - Z;

        rnorm = norm(C-Z,'fro');
        snorm = rho*norm(Z-Zold,'fro');

        if rnorm < tol && snorm < tol
            break;
        end
    end
end
