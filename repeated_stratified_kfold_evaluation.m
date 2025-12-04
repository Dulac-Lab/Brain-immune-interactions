function metrics_summary = repeated_stratified_kfold_evaluation(X_raw, y, lambda, alpha, num_iter, kfold, feature_names, class_names, use_parallel)
    if nargin < 5, num_iter = 100; end
    if nargin < 6, kfold = 5; end
    if nargin < 7, feature_names = arrayfun(@(x) sprintf('F%d', x), 1:size(X_raw, 2), 'UniformOutput', false); end
    if nargin < 8, class_names = arrayfun(@(x) sprintf('Class %d', x), 1:numel(unique(y)), 'UniformOutput', false); end
    if nargin < 9, use_parallel = true; end

    num_classes = numel(unique(y));
    acc_all = zeros(num_iter, 1);
    logloss_all = zeros(num_iter, 1);
    auc_all = zeros(num_iter, 1);
    f1_macro_all = zeros(num_iter, 1);
    mse_all = zeros(num_iter, 1);
    mse_class_all = zeros(num_iter, num_classes);
    B_all = cell(num_iter, 1);

    y_true_all = cell(num_iter, 1);
    probs_all = cell(num_iter, 1);
    y_pred_all = cell(num_iter, 1);

    shap_sum_all = zeros(num_classes, size(X_raw, 2), num_iter);
    shap_count_all = zeros(1, num_iter);
    conf_all = zeros(num_classes, num_classes, num_iter);
    class_count_all = zeros(num_classes, num_iter);

    if use_parallel
        parfor rep = 1:num_iter
            metrics = evaluate_one_rep(X_raw, y, lambda, alpha, kfold, num_classes);
            acc_all(rep) = metrics.acc;
            logloss_all(rep) = metrics.logloss;
            auc_all(rep) = metrics.auc;
            f1_macro_all(rep) = metrics.f1;
            mse_all(rep) = metrics.mse;
            mse_class_all(rep, :) = metrics.mse_class;
            B_all{rep} = metrics.B_avg;
            y_true_all{rep} = metrics.y_true;
            y_pred_all{rep} = metrics.y_pred;
            probs_all{rep} = metrics.probs;
            shap_sum_all(:, :, rep) = metrics.shap_sum;
            shap_count_all(rep) = metrics.shap_count;
            conf_all(:, :, rep) = metrics.confusion;
            class_count_all(:, rep) = metrics.class_count;
        end
    else
        for rep = 1:num_iter
            metrics = evaluate_one_rep(X_raw, y, lambda, alpha, kfold, num_classes);
            acc_all(rep) = metrics.acc;
            logloss_all(rep) = metrics.logloss;
            auc_all(rep) = metrics.auc;
            f1_macro_all(rep) = metrics.f1;
            mse_all(rep) = metrics.mse;
            mse_class_all(rep, :) = metrics.mse_class;
            B_all{rep} = metrics.B_avg;
            y_true_all{rep} = metrics.y_true;
            y_pred_all{rep} = metrics.y_pred;
            probs_all{rep} = metrics.probs;
            shap_sum_all(:, :, rep) = metrics.shap_sum;
            shap_count_all(rep) = metrics.shap_count;
            conf_all(:, :, rep) = metrics.confusion;
            class_count_all(:, rep) = metrics.class_count;
        end
    end

    shap_mean_abs = sum(shap_sum_all, 3) ./ sum(shap_count_all);
    for c = 1:num_classes
        [sorted_vals, idx] = sort(shap_mean_abs(c, :), 'descend');
        shap_feature_rankings(c).class = c;
        shap_feature_rankings(c).features = idx(1:10);
        shap_feature_rankings(c).mean_abs_shap = sorted_vals(1:10);
    end

    confusion_matrix_avg = sum(conf_all, 3) ./ max(sum(class_count_all, 2), 1);
    mse_class_avg = mean(mse_class_all, 1);
    mse_class_se = std(mse_class_all, 0, 1) / sqrt(num_iter);

    figure;
    imagesc(confusion_matrix_avg);
    colormap(parula);
    colorbar;
    axis square;
    xticks(1:num_classes); yticks(1:num_classes);
    xlabel('Predicted Class'); ylabel('True Class');
    title('Normalized Confusion Matrix (per class)');

    theta = linspace(0, 2*pi, num_classes + 1);
    data = [mse_class_avg mse_class_avg(1)];
    stderr = [mse_class_se mse_class_se(1)];
    figure;
    pax = polaraxes;
    polarplot(pax, theta, data, '-o', 'LineWidth', 2);
    hold(pax, 'on');
    polarplot(pax, theta, data + stderr, '--', 'Color', [0.6 0.6 0.6]);
    polarplot(pax, theta, max(0, data - stderr), '--', 'Color', [0.6 0.6 0.6]);
    thetaticks(rad2deg(theta(1:end-1)));
    thetaticklabels(class_names);
    title('Per-Class MSE (Mean ± SE)');
    rlim([0 max(data + stderr) * 1.2]);

    plot_feature_importance_by_class(B_all, feature_names, class_names);
    plot_shap_summary_violin_all_classes(X_raw, B_all, feature_names);

    metrics_summary = struct();
    metrics_summary.accuracy_mean = mean(acc_all);
    metrics_summary.accuracy_std = std(acc_all);
    metrics_summary.logloss_mean = mean(logloss_all);
    metrics_summary.auc_mean = mean(auc_all);
    metrics_summary.f1_macro_mean = mean(f1_macro_all);
    metrics_summary.mse_mean = mean(mse_all);
    metrics_summary.mse_class_avg = mse_class_avg;
    metrics_summary.mse_class_se = mse_class_se;
    metrics_summary.acc_all = acc_all;
    metrics_summary.f1_macro_all = f1_macro_all;
    metrics_summary.auc_all = auc_all;
    metrics_summary.mse_all = mse_all;
    metrics_summary.y_true_all = y_true_all;
    metrics_summary.y_pred_all = y_pred_all;
    metrics_summary.probs_all = probs_all;
    metrics_summary.B_all = B_all;
    metrics_summary.shap_mean_abs = shap_mean_abs;
    metrics_summary.shap_feature_rankings = shap_feature_rankings;
    metrics_summary.confusion_matrix_avg = confusion_matrix_avg;
end