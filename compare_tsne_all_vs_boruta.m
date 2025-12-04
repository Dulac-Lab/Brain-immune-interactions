function compare_tsne_all_vs_boruta(X, X_boruta, y, class_names)
    % X         : full feature matrix (n x p)
    % X_boruta  : Boruta-selected features (n x k)
    % y         : labels 

    if nargin < 4
        class_names = arrayfun(@(i) sprintf('Class %d', i), unique(y), 'UniformOutput', false);
    end

    y = categorical(y); 

    % Apply t-SNE
    mapped_all = tsne(zscore(X));
    mapped_boruta = tsne(zscore(X_boruta));


    figure;

    subplot(1, 2, 1);
    gscatter(mapped_all(:,1), mapped_all(:,2), y);
    title('t-SNE (All Features)');
    xlabel('tSNE-1'); ylabel('tSNE-2'); grid on;

    subplot(1, 2, 2);
    gscatter(mapped_boruta(:,1), mapped_boruta(:,2), y);
    title('t-SNE (Boruta-Selected Features)');
    xlabel('tSNE-1'); ylabel('tSNE-2'); grid on;

    sgtitle('Comparison of t-SNE: All Features vs. Boruta-Selected');
end