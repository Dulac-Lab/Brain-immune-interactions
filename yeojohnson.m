function yt = yeojohnson(x, lambda)
    %   x       : Input data vector
 
    yt = zeros(size(x));
    
    pos_idx = x >= 0;
    if lambda ~= 0
        yt(pos_idx) = ((x(pos_idx) + 1).^lambda - 1) / lambda;
    else
        yt(pos_idx) = log(x(pos_idx) + 1);
    end

    neg_idx = x < 0;
    if lambda ~= 2
        yt(neg_idx) = -(((-x(neg_idx) + 1).^(2 - lambda) - 1) / (2 - lambda));
    else
        yt(neg_idx) = -log(-x(neg_idx) + 1);
    end
end
