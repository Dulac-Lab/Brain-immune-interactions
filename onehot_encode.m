function Y = onehot_encode(y, num_classes)
% helper function
    y = y(:);                           
    n = length(y);
    Y = zeros(n, num_classes);
    assert(all(y >= 1 & y <= num_classes), 'y must contain values in 1:num_classes');
    idx = sub2ind(size(Y), (1:n)', y);
    Y(idx) = 1;
end

