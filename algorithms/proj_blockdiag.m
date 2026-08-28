function P = proj_blockdiag(C,blocks)

    P = zeros(size(C));

    for b = 1:numel(blocks)
        ind = blocks{b};
        P(ind,ind) = C(ind,ind);
    end

    P = (P+P')/2;

end