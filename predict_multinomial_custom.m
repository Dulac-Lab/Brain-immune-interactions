function [preds, probs] = predict_multinomial_custom(X, B)
    X = [ones(size(X, 1), 1), zscore(X)];
    scores = X * B;
    scores = scores - max(scores, [], 2);
    probs = exp(scores);
    probs = probs ./ sum(probs, 2);
    [~, preds] = max(probs, [], 2);
end