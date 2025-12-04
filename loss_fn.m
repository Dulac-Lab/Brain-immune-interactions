function [loss, grad] = loss_fn(Bvec, X, Y, lambda, alpha, k)
    [n, p] = size(X);
    B = reshape(Bvec, p, k);

    scores = X * B;
    scores = scores - max(scores, [], 2);
    P = exp(scores);
    P = P ./ sum(P, 2);

    loglik = sum(Y .* log(P), 'all');
    B_reg = B(2:end, :);

    L1 = sum(abs(B_reg), 'all');
    L2 = sum(B_reg.^2, 'all');
    penalty = lambda * (alpha * L1 + (1 - alpha)/2 * L2);
    loss = -loglik + penalty;

    grad_matrix = X' * (P - Y);
    grad_matrix(2:end, :) = grad_matrix(2:end, :) + lambda * ...
        ((1 - alpha) * B_reg + alpha * sign(B_reg + 1e-4));

    grad = grad_matrix(:);
end
