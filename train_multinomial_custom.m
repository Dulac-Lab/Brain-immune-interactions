function [B_opt, loss_hist] = train_multinomial_custom(X, y, lambda, alpha)
    % Inputs:
    % X: n x p feature matrix
    % y: n x 1 class labels 
    % lambda: regularization strength
    % alpha: elastic net mixing (0 = ridge, 1 = lasso)

    [n, p_raw] = size(X);
    X = [ones(n, 1), zscore(X)];  % Standardize and add intercept
    p = size(X, 2);
    k = numel(unique(y));

    Y = onehot_encode(y, k);
    B0 = zeros(p * k, 1);

    global LOSS_LOG;
    LOSS_LOG = [];

    options = optimoptions('fminunc', 'GradObj', 'on', 'Display', 'off', ...
        'MaxIter', 500, 'OutputFcn', @log_loss, 'Algorithm', 'quasi-newton');

    try
        [B_opt_vec, fval, exitflag, output] = fminunc(@(B) loss_fn(B, X, Y, lambda, alpha, k), ...
                                                      B0, options);

        if exitflag <= 0 || output.funcCount < 5
            warning('fminunc failed or exited early. Falling back to fmincon...');
            error('Trigger fallback');
        end
    catch
        options_con = optimoptions('fmincon', ...
            'SpecifyObjectiveGradient', true, ...
            'Display', 'off', ...
            'MaxIter', 500, ...
            'Algorithm', 'interior-point');

        B_opt_vec = fmincon(@(B) loss_fn(B, X, Y, lambda, alpha, k), ...
                            B0, [], [], [], [], [], [], [], options_con);
    end

    B_opt = reshape(B_opt_vec, p, k);
    loss_hist = LOSS_LOG;
end
