function metrics = evaluate_multiclass(y_true, probs, y_pred, num_classes)

% Inputs:
%   y_true     : true class labels (n x 1)
%   probs      : predicted probabilities (n x k)
%   y_pred     : predicted class labels (n x 1)
%   num_classes: number of classes (k)

% Output:
%   metrics: struct with fields:
%     logloss, accuracy, precision, recall, f1, auc, avg_auc, macro_f1

    n = length(y_true);
    metrics = struct();

    % --- Log Loss ---
    probs = max(min(probs, 1 - 1e-15), 1e-15);  % clip for log stability
    idx = sub2ind(size(probs), (1:n)', y_true);
    metrics.logloss = -mean(log(probs(idx)));

    % --- Accuracy ---
    metrics.accuracy = mean(y_pred == y_true);

    % --- Per-class Metrics ---
    precision = zeros(num_classes, 1);
    recall    = zeros(num_classes, 1);
    f1        = zeros(num_classes, 1);
    auc       = zeros(num_classes, 1);

    for c = 1:num_classes
        y_bin = (y_true == c);
        y_pred_bin = (y_pred == c);
        p = sum(y_pred_bin & y_bin) / max(sum(y_pred_bin), 1);
        r = sum(y_pred_bin & y_bin) / max(sum(y_bin), 1);
        precision(c) = p;
        recall(c) = r;
        f1(c) = 2 * p * r / max(p + r, 1e-15);

        [~, ~, ~, auc(c)] = perfcurve(y_bin, probs(:, c), 1);
    end

    metrics.precision = precision;
    metrics.recall = recall;
    metrics.f1 = f1;
    metrics.auc = auc;
    metrics.avg_auc = mean(auc);
    metrics.macro_f1 = mean(f1);
end