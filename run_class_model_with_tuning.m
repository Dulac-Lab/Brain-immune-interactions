function final_output = run_class_model_with_tuning(X, y, lambda_grid, alpha_grid, num_iter,kfold, feature_names, class_names, metric_name, use_parallel)


    if nargin < 10, use_parallel = false; end
    if nargin < 9, metric_name = 'f1'; end

    grid_results = grid_search_evaluation(X, y, lambda_grid, alpha_grid, 1, kfold, ...
                                          feature_names, class_names, metric_name, use_parallel);

    temp_results = struct();
    temp_results.grid_search_results = grid_results;

    metric_map = containers.Map( ...
        {'f1', 'accuracy', 'auc', 'logloss', 'mse'}, ...
        {'f1_macro_mean', 'accuracy_mean', 'auc_mean', 'logloss_mean', 'mse_mean'} ...
    );
    if isKey(metric_map, lower(metric_name))
        full_metric_name = metric_map(lower(metric_name));
    else
        error('Unknown metric: %s', metric_name);
    end

    best_params_table = extract_best_params_per_metric(temp_results);
    idx = find(strcmp(best_params_table.Metric, full_metric_name));
    if isempty(idx)
        error('Metric %s not found in best_params_table.', full_metric_name);
    end

    best_lambda = best_params_table.Lambda(idx);
    best_alpha = best_params_table.Alpha(idx);

    metrics_summary = repeated_stratified_kfold_evaluation(X, y, best_lambda, best_alpha, ...
                                                           num_iter, kfold, feature_names, ...
                                                           class_names, use_parallel);

    final_output = struct();
    final_output.metrics_summary = metrics_summary;
    final_output.grid_search_results = grid_results;
    final_output.best_lambda = best_lambda;
    final_output.best_alpha = best_alpha;
end