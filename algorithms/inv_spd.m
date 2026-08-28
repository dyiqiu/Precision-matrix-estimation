function X = inv_spd(C)

    L = chol(C,'lower');
    X = L'\(L\eye(size(C,1)));
    X = (X+X')/2;

end