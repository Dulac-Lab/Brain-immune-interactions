function lambda_opt = yeojohnson_opt_lambda(x)
    % Estimate optimal lambda for Yeo-Johnson transform 
    x = x(~isnan(x));  
 
    objFun = @(lambda) -yeojohnson_log_likelihood(x, lambda);
    
 
    lambda_opt = fminbnd(objFun, -5, 5);  
end

function logL = yeojohnson_log_likelihood(x, lambda)
    y = yeojohnson(x, lambda);
    n = length(y);
    mu = mean(y);
    sigma2 = var(y);
  
    pos_idx = x >= 0;
    neg_idx = x < 0;
    J = zeros(size(x));
    if lambda ~= 0
        J(pos_idx) = (x(pos_idx) + 1).^(lambda - 1);
    else
        J(pos_idx) = 1 ./ (x(pos_idx) + 1);
    end

    if lambda ~= 2
        J(neg_idx) = (-x(neg_idx) + 1).^(1 - lambda);
    else
        J(neg_idx) = 1 ./ (-x(neg_idx) + 1);
    end

    logL = -0.5 * n * log(2 * pi * sigma2) - sum((y - mu).^2) / (2 * sigma2) + sum(log(J));
end
