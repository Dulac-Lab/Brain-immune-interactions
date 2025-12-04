function plot_horizontal_violin_grid(metrics_summary, feature_names, class_names, topN, class_colors)
% Horizontal violin layout
% Inputs:
%   metrics_summary : output from repeated_stratified_kfold_evaluation
%   feature_names   : 1 x p cell array
%   class_names     : 1 x k cell array
%   topN            : number of top features to display
%   class_colors    
if nargin < 4, topN = 10; end
if nargin < 5
    error('You must provide class_colors as a [k x 3] RGB array');
end

B_all = metrics_summary.B_all;
num_runs = length(B_all);
[p_plus1, num_classes] = size(B_all{1});
p = p_plus1 - 1;


coeff_accum = zeros(p, num_classes, num_runs);
for i = 1:num_runs
    coeff_accum(:, :, i) = B_all{i}(2:end, :);  % exclude intercept
end

% Select top-N features by global importance
[~, top_idx] = maxk(max(abs(mean(coeff_accum, 3)), [], 2), topN);
feat_labels = feature_names(top_idx);



% Create figure
figure('Color', 'w', 'Position', [100 100 1000 120 + 150 * topN]);

for f = 1:topN
    subplot(topN, 1, f);
    hold on;

    data = [];
    group_labels = {};
    for c = 1:num_classes
        vals = squeeze(coeff_accum(top_idx(f), c, :));
        data = [data; vals];
        group_labels = [group_labels; repmat(class_names(c), num_runs, 1)];
    end
    group_cat = categorical(group_labels, class_names);


    h = violinplot(data, group_cat,'ShowData', false,'ViolinAlpha', 0.8, 'Width', 0.4, ...
        'GroupOrder', class_names, 'ShowMean', true,'ShowBox', false);

    % Apply class-specific colors
    for c = 1:num_classes
        h(c).ViolinColor = {class_colors(c, :)};
        h(c).ScatterPlot.Visible = 'off';
    end

    % Set symmetric ylim per feature
    all_vals_f = squeeze(coeff_accum(top_idx(f), :, :));
    max_abs_val = ceil(max(abs(all_vals_f(:))) * 1.1);
    ylim([-max_abs_val, max_abs_val]);

    % Labels and format
    title(sprintf('Feature: %s', feature_names{top_idx(f)}), 'FontWeight', 'normal');
    set(gca, 'YGrid', 'off', 'Box', 'off', 'FontSize', 8, ...
        'TickDir', 'out', 'Color', 'none');

    if f ~= topN
        set(gca, 'XTickLabel', []);
    else
        xlabel('Class');
    end
end


% sgtitle('Grouped Horizontal Violin Plot (Top Features)', 'FontSize', 12, 'FontWeight', 'bold');
end