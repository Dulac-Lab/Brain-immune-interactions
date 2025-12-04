function metrics = evaluate_one_rep(X_raw, y, lambda, alpha, kfold, num_classes)
    cv_outer = cvpartition(y, 'HoldOut', 1 - 0.75);
    X_pool = X_raw(cv_outer.training, :);
    y_pool = y(cv_outer.training);

    cv_kfold = cvpartition(y_pool, 'KFold', kfold);

    y_holdout_all = [];
    y_pred_holdout_all = [];
    probs_holdout_all = [];
    mse_rep = [];
    mse_class_rep = zeros(kfold, num_classes);
    B_kfold_all = cell(kfold, 1);

    shap_abs_sum = zeros(num_classes, size(X_raw, 2));
    shap_abs_count = 0;
    confusion_sum = zeros(num_classes, num_classes);
    class_counts = zeros(num_classes, 1);

    for fold = 1:kfold
        train_idx = cv_kfold.training(fold);
        test_idx = cv_kfold.test(fold);

        X_train = X_pool(train_idx, :);
        y_train = y_pool(train_idx);
        X_test = X_pool(test_idx, :);
        y_test = y_pool(test_idx);

        mu = mean(X_train);
        sigma = std(X_train);
        sigma(sigma == 0) = 1;

        X_train_std = (X_train - mu) ./ sigma;
        X_test_std = (X_test - mu) ./ sigma;

        [B, ~] = train_multinomial_custom(X_train_std, y_train, lambda, alpha);
        B_kfold_all{fold} = B;

        [y_pred, probs] = predict_multinomial_custom(X_test_std, B);
        metrics_f = evaluate_multiclass(y_test, probs, y_pred, num_classes);

        Y_true_onehot = zeros(size(probs));
        for i = 1:length(y_test)
            Y_true_onehot(i, y_test(i)) = 1;
        end
        mse_rep(end+1) = mean((Y_true_onehot - probs).^2, 'all');
        for c = 1:num_classes
            mse_class_rep(fold, c) = mean((Y_true_onehot(:, c) - probs(:, c)).^2);
        end

        y_holdout_all = [y_holdout_all; y_test];
        y_pred_holdout_all = [y_pred_holdout_all; y_pred];
        probs_holdout_all = [probs_holdout_all; probs];

        for c = 1:num_classes
            beta_c = B(2:end, c);
            shap_c = abs(X_test_std .* beta_c');
            shap_abs_sum(c, :) = shap_abs_sum(c, :) + sum(shap_c, 1);
        end
        shap_abs_count = shap_abs_count + size(X_test_std, 1);

        cm = confusionmat(y_test, y_pred, 'Order', 1:num_classes);
        confusion_sum = confusion_sum + cm;
        for c = 1:num_classes
            class_counts(c) = class_counts(c) + sum(y_test == c);
        end
    end

    metrics = struct();
    metrics.acc = mean([metrics_f.accuracy]);
    metrics.logloss = mean([metrics_f.logloss]);
    metrics.auc = mean([metrics_f.avg_auc]);
    metrics.f1 = mean([metrics_f.macro_f1]);
    metrics.mse = mean(mse_rep);
    metrics.mse_class = mean(mse_class_rep, 1);
    metrics.B_avg = mean(cat(3, B_kfold_all{:}), 3);
    metrics.y_true = y_holdout_all;
    metrics.y_pred = y_pred_holdout_all;
    metrics.probs = probs_holdout_all;
    metrics.shap_sum = shap_abs_sum;
    metrics.shap_count = shap_abs_count;
    metrics.confusion = confusion_sum;
    metrics.class_count = class_counts;
end