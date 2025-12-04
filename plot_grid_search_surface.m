function plot_grid_search_surface(results, metric_name)

    lambda_vals = sort(unique([results.lambda]));
    alpha_vals = sort(unique([results.alpha]));

    supported_metrics = {'f1_macro_mean', 'accuracy_mean', 'auc_mean', 'logloss_mean', 'mse_mean'};
    metric_labels = containers.Map( ...
        supported_metrics, ...
        {'F1 Score', 'Accuracy', 'AUC', 'Log Loss', 'MSE'} );

    if strcmpi(metric_name, 'all')
        for i = 1:length(supported_metrics)
            plot_smoothed_metric_surface(results, lambda_vals, alpha_vals, ...
                supported_metrics{i}, metric_labels(supported_metrics{i}));
        end
    elseif ismember(metric_name, supported_metrics)
        plot_smoothed_metric_surface(results, lambda_vals, alpha_vals, ...
            metric_name, metric_labels(metric_name));
    else
        error('Unsupported metric. Choose one of: %s', strjoin(supported_metrics, ', '));
    end
end

