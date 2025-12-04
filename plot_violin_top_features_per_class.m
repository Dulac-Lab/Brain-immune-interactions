function plot_violin_top_features_per_class(metrics_summary, feature_names, class_names, topN, class_colors)
% For each class, show a horizontal violin plot of its top-N features
% Inputs:
%   metrics_summary : output from repeated_stratified_kfold_evaluation
%   feature_names   : 1 x p cell array
%   class_names     : 1 x k cell array
%   topN            : number of top features per class
%   class_colors    : RGB color array (0–1) for each class

if nargin < 5
    error('error');
end

B_all = metrics_summary.B_all;
num_runs = length(B_all);
[p_plus1, num_classes] = size(B_all{1});
p = p_plus1 - 1;

% Collect coefficients: [p x k x num_runs]
coeff_accum = zeros(p, num_classes, num_runs);
for i = 1:num_runs
    coeff_accum(:, :, i) = B_all{i}(2:end, :);  % exclude intercept
end

% Setup figure
figure('Color', 'w', 'Position', [100 100 900 150 * num_classes]);

for c = 1:num_classes
    subplot(num_classes, 1, c);
    hold on;

    % === Select top-N features for this class ===
    beta_c = mean(coeff_accum(:, c, :), 3);  % [p x 1]
    [~, top_idx] = maxk(abs(beta_c), topN);
    feat_labels = feature_names(top_idx);

    % === Collect data for violin plot ===
    data = [];
    group_labels = {};
    for f = 1:topN
        vals = squeeze(coeff_accum(top_idx(f), c, :));  % [num_runs x 1]
        data = [data; vals];
        group_labels = [group_labels; repmat(feat_labels(f), num_runs, 1)];
    end

    group_cat = categorical(group_labels, feat_labels);  % fixed order

    % === Violin plot ===
    h = violinplot(data, group_cat, 'ShowData', false, 'ViolinAlpha', 0.8, ...
        'Width', 0.4, 'GroupOrder', feat_labels, 'ShowMean', true, 'ShowBox', false);

    for i = 1:numel(h)
        h(i).ViolinColor = {class_colors(c, :)};
        h(i).ScatterPlot.Visible = 'off';
    end


    title(sprintf('Top-%d Features for Class: %s', topN, class_names{c}), 'FontWeight', 'normal');
    set(gca, 'YGrid', 'on', 'Box', 'off', 'TickDir', 'out','FontSize', 8, 'Color', 'none');

    all_vals_c = squeeze(coeff_accum(top_idx, c, :));
    max_abs_val = ceil(max(abs(all_vals_c(:))) * 1.1);
    ylim([-max_abs_val, max_abs_val]);

    yline(0, '--k', 'LineWidth', 0.8);
    
    if c ~= num_classes
        set(gca, 'XTickLabel', []);
    else
        xlabel('Feature');
    end
end

sgtitle('Top-N Feature Coefficients per Class (Violin)', 'FontSize', 12, 'FontWeight', 'bold');
end