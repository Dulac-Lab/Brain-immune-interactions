function plot_smoothed_metric_surface(results, lambda_vals, alpha_vals, metric_field, metric_label)
    Z = nan(length(alpha_vals), length(lambda_vals));
    for i = 1:length(results)
        row = find(alpha_vals == results(i).alpha);
        col = find(lambda_vals == results(i).lambda);
        if isfield(results(i).metrics, metric_field)
            val = results(i).metrics.(metric_field);
            Z(row, col) = val;
        end
    end

    lower_is_better = any(strcmp(metric_field, {'logloss_mean', 'mse_mean'}));
    if lower_is_better
        [best_val, best_idx] = min(Z(:));
    else
        [best_val, best_idx] = max(Z(:));
    end
    [best_row, best_col] = ind2sub(size(Z), best_idx);
    best_alpha = alpha_vals(best_row);
    best_lambda = lambda_vals(best_col);

    %  interpolation grid
    lambda_fine = linspace(min(log10(lambda_vals)), max(log10(lambda_vals)), 100);
    alpha_fine = linspace(min(alpha_vals), max(alpha_vals), 100);
    [X, Y] = meshgrid(log10(lambda_vals), alpha_vals);
    [Xq, Yq] = meshgrid(lambda_fine, alpha_fine);
    Zq = interp2(X, Y, Z, Xq, Yq, 'makima');

    % === Surface plot ===
    figure;
    surf(Xq, Yq, Zq, 'EdgeColor', 'none');
    hold on;
    plot3(log10(best_lambda), best_alpha, best_val, 'rp', ...
          'MarkerFaceColor', 'r', 'MarkerSize', 10);
    hold off;
    xlabel('log_{10}(\lambda)');
    ylabel('\alpha');
    zlabel(metric_label);
    title(sprintf('Smoothed Tuning Surface (%s)', metric_label));
    legend('Smoothed Surface', 'Best (λ, α)', 'Location', 'best');
    colorbar;
    view(135, 30);

    % === Heatmap plot ===
    figure;
    imagesc(lambda_fine, alpha_fine, Zq);
    set(gca, 'YDir', 'normal');
    hold on;
    plot(log10(best_lambda), best_alpha, 'rp', ...
         'MarkerFaceColor', 'r', 'MarkerSize', 10);
    hold off;
    xlabel('log_{10}(\lambda)');
    ylabel('\alpha');
    title(sprintf('Smoothed Tuning Heatmap (%s)', metric_label));
    colorbar;
end