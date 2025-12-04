function plot_feature_importance_by_class(B_all, feature_names, class_names)
    num_runs = length(B_all);
    [p_plus1, k] = size(B_all{1});
    p = p_plus1 - 1;

    importance = zeros(p, k);

    for t = 1:num_runs
        B = B_all{t};
        importance = importance + abs(B(2:end, :));  % exclude intercept
    end

    % Average 
    importance = importance / num_runs;

    importance = importance ./ max(importance, [], 1);

    % Plot
    figure;
    N = 5;  % number of top features to label
ncols = ceil(sqrt(k));
nrows = ceil(k / ncols);
for c = 1:k
    subplot(nrows, ncols, c);

    [~, sorted_idx] = sort(importance(:, c), 'descend');
    top_idx = sorted_idx(1:N);

    % Plot all bars
    b = bar(importance(:, c), 'EdgeColor', 'none');
b.FaceColor = 'flat'; 
colors = repmat([0.7 0.7 0.7], p, 1);  
colors(top_idx, :) = repmat([1 0 0], length(top_idx), 1);  % top bars in red
b.CData = colors;


    title(sprintf('Class %s', class_names{c}));
   [top_idx_sorted, reorder] = sort(top_idx);
    xticks(top_idx_sorted);
    xticklabels(feature_names(top_idx(reorder)));
    xtickangle(90);
    ylabel('|Coeff| (Normalized)');
    ylim([0 1.05]);
    grid off;
    set(gca, 'box', 'off', 'color', 'none', 'TickDir', 'out');
end
sgtitle('Top-N Max-Normalized Feature Importance by Class');


    sgtitle('Max-Normalized Feature Importance by Class');
end
