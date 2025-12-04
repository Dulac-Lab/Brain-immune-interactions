function plot_shap_horizontal_violin_per_class(X_raw, B_all, feature_names, topN, class_names)
% SHAP-style signed violins
% Inputs:
%   X_raw         - (n x p) raw feature matrix
%   B_all         - from model iterations
%   feature_names - 1 x p cell array
%   topN          - number of top features to display
%   class_names   - 1 x k cell array of class labels

if nargin < 4, topN = 10; end
if nargin < 5
    k = size(B_all{1}, 2);
    class_names = arrayfun(@(x) sprintf('Class %d', x), 1:k, 'UniformOutput', false);
end

[n, p] = size(X_raw);
X_std = zscore(X_raw);
num_iter = length(B_all);
k = size(B_all{1}, 2);  % number of classes

% For each class
for c = 1:k
    shap_sum = zeros(n, p);
    for i = 1:num_iter
        B = B_all{i};
        beta = B(2:end, c);  % exclude intercept
        shap_sum = shap_sum + (X_std .* beta');  % retain sign
    end

    shap_vals = shap_sum / num_iter;
    mean_shap = mean(abs(shap_vals), 1);
    [~, sorted_idx] = sort(mean_shap, 'descend');
    idx = sorted_idx(1:min(topN, p));

    shap_sorted = shap_vals(:, idx);
    feature_vals_sorted = X_std(:, idx);
    feature_names_sorted = feature_names(idx);

    % Plot
    cmap = jet(256);
    figure;
    hold on;
    for i = 1:length(idx)
        y = shap_sorted(:, i);
        x = i + 0.2 * randn(size(y));  % jitter
        fv = feature_vals_sorted(:, i);
        norm_vals = round(rescale(fv, 0, 255)) + 1;
        scatter(y, x, 15, cmap(norm_vals, :), 'filled', 'MarkerFaceAlpha', 0.6);
    end

    yticks(1:length(idx));
    yticklabels(feature_names_sorted);
    xlabel('SHAP value (impact on model output)');
    ylabel('Feature');
    title(sprintf('SHAP Summary for %s', class_names{c}));
    colormap(cmap);
    cb = colorbar;
    cb.Ticks = [0 1];
    cb.TickLabels = {'Low', 'High'};
    ylabel(cb, 'Standardized Feature Value');
    grid on;
end
end