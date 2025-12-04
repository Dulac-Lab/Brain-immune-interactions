function [selected_features, mean_importance] = boruta(X, y, max_iter)
  
    % X - input matrix 
    % y -  identifier
    % max_iter - maximum iterations

    n_features = size(X, 2);
    feature_names = 1:n_features;
    selected = false(1, n_features);
    tentative = true(1, n_features);

    for iter = 1:max_iter

        % Create shadow features by permuting original ones
        shadowX = X(:, randperm(n_features)); % shuffle columns
        shadowX = shadowX(randperm(size(X, 1)), :); % shuffle rows
        shadow_names = strcat("shadow_", string(1:n_features));

        % Combine original and shadow features
        X_augmented = [X, shadowX];

        rf = TreeBagger(100, X_augmented, y,'Method', 'classification','OOBPrediction', 'on', ...
                        'OOBPredictorImportance', 'on');

        importances = rf.OOBPermutedPredictorDeltaError;

        imp_real = importances(1:n_features);
        imp_shadow = importances(n_features+1:end);
        all_importances(iter, :) = imp_real;
        max_shadow_imp = max(imp_shadow);
        normp=0.95;
        % Compare importances
        for i = 1:n_features
            if tentative(i)
                if imp_real(i) > max_shadow_imp*normp
                    selected(i) = true;
                    tentative(i) = false;
                elseif imp_real(i) < max_shadow_imp*normp
                    tentative(i) = false; % reject
                end
            end
        end

        if all(~tentative)
            break;
        end
    end
    mean_importance = mean(all_importances, 1);
    selected_features = find(selected);
end
