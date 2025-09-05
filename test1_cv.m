kernel_z = @(z1, z2) exp(-norm(z1-z2)^2/width_z^2);
% Train by cross-validation
K_cv = 5; 
% figure; tiledlayout(1, 3, 'TileSpacing', 'Compact', 'Padding', 'tight'); colors = lines(K_cv); 
x_pred_error = 0;
for cv_count = 1:K_cv
    validation_index = floor((cv_count-1)/K_cv*n)+1:floor(cv_count/K_cv*n);
    training_index = setdiff(1:n, validation_index);
    n_validation = length(validation_index); n_training = length(training_index);
    G_training = zeros(n_training, n_training);
    for i1 = 1:n_training
        for i2 = 1:n_training
            G_training(i1, i2) = kernel_z(z_KRR(training_index(i1),:), z_KRR(training_index(i2),:));
        end
    end
    c = (G_training + reg_KRR*eye(n_training))\x_KRR(training_index, :);
    G_validation = zeros(n_validation, n_training);
    for i1 = 1:n_validation
        for i2 = 1:n_training
            G_validation(i1, i2) = kernel_z(z_KRR(validation_index(i1),:), z_KRR(training_index(i2),:));
        end
    end
    x_pred = G_validation*c; x_validation = x_KRR(validation_index, :); 
    x_pred_error = x_pred_error + 1/n_validation*norm(x_pred-x_validation, 'F')^2;
    % for k = 1:3
    %     nexttile(k); 
    %     xlabel(['$x_{', num2str(k), '}$'], 'Interpreter', 'latex'), 
    %     ylabel(['$\widehat{\zeta_{', num2str(k), '}^\dagger}(\tilde{\zeta})$'], 'Interpreter', 'latex'), 
    %     hold on, scatter(x_validation(:, k), x_pred(:, k), 12, colors(cv_count,:));
    %     hold on, plot([min(x_KRR(:, k))-2.5, max(x_KRR(:, k))+2.5], [min(x_KRR(:, k))-2.5, max(x_KRR(:, k))+2.5], 'k'); 
    % end
end
x_pred_error = x_pred_error/K_cv;