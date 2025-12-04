function results = grid_search_evaluation(X_raw, y, lambda_grid, alpha_grid, num_iter, kfold, feature_names, class_names, metric_name, use_parallel)

% Inputs:
%   X_raw, y           : dataset
%   lambda_grid        : vector of lambda values
% Output:
%   results: struct array of grid results, including best parameters

    if nargin < 10, use_parallel = false; end
    if nargin < 9, metric_name = 'f1'; end

    n_lambda = numel(lambda_grid);
    n_alpha = numel(alpha_grid);
    total_runs = n_lambda * n_alpha;

    results(total_runs) = struct('lambda', [], 'alpha', [], 'metrics', [], 'score', []);

    if use_parallel
        parpool('local', 'IdleTimeout', 120);
               parfor i = 1:total_runs
            [li, aj] = ind2sub([n_lambda, n_alpha], i);
            lambda = lambda_grid(li);
            alpha = alpha_grid(aj);
       
            metrics = repeated_stratified_kfold_evaluation(X_raw, y, lambda, alpha, num_iter, kfold, feature_names, class_names, false);
        
            score = select_score(metrics, metric_name);
        
            results(i).lambda = lambda;
            results(i).alpha = alpha;
            results(i).metrics = metrics;
            results(i).score = score;
        end
    else
        for i = 1:total_runs
            [li, aj] = ind2sub([n_lambda, n_alpha], i);
            lambda = lambda_grid(li);
            alpha = alpha_grid(aj);

            metrics = repeated_stratified_kfold_evaluation(X_raw, y, lambda, alpha, num_iter, kfold, feature_names, class_names, false);

            score = select_score(metrics, metric_name);
            results(i).lambda = lambda;
            results(i).alpha = alpha;
            results(i).metrics = metrics;
            results(i).score = score;
        end
    end

    % Sort by chosen metric descending
    [~, sorted_idx] = sort([results.score], 'descend');
    results = results(sorted_idx);
    fprintf('\n Best hyperparameters by %s: λ=%.4f, α=%.2f, Score=%.4f\n', ...
        metric_name, results(1).lambda, results(1).alpha, results(1).score);
end

%%
function score = select_score(metrics, metric_name)
    switch lower(metric_name)
        case 'accuracy'
            score = metrics.accuracy_mean;
        case 'f1'
            score = metrics.f1_macro_mean;
        case 'auc'
            score = metrics.auc_mean;
        case 'logloss'
            score = -metrics.logloss_mean;
        case 'mse'
            score = metrics.mse_mean;
        otherwise
            error('Unknown metric: %s', metric_name);
    end
end
