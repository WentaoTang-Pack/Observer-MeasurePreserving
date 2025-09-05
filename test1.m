addpath('C:\Users\wtang23\Dropbox\1 - Manuscripts\036Koopman-Automatica2025\Codes-SpecRKHS-Conradie\utils');

%% 1. Sampling
n = 1000; % sample size
orbits = cell(1, n);
pf = parfor_progress(n);
pfcleanup = onCleanup(@() delete(pf));
for i = 1:n
    x = (2*rand(3, 1)-1)*5;
    x_orbit = Lorenz_simulate(x, 0.01, 3.0); 
    orbits{i} = x_orbit(end-100:end, :); 
    parfor_progress(pf);
end
figure; view(3); hold on  
for i = 1:n
    scatter3(orbits{i}(:, 1), orbits{i}(:, 2), orbits{i}(:, 3), 12, (0:100)/100, 'filled');
end
xlabel('$x_1$', 'Interpreter', 'latex'), ylabel('$x_2$', 'Interpreter', 'latex'), 
zlabel('$x_3$', 'Interpreter', 'latex'), grid on; 

%% 2. Calculate zeta values
m = 3; b = 0.9; h = @(x) x(2); 
l_range = [10, 25, 50, 75, 100];
z = cell(1, length(l_range));
for l_count = 1:length(l_range)
    l = l_range(l_count);
    for i = 1:n
        for k = 0:m-1
            temp = 0;
            for t = 0:l-m
                temp = temp + nchoosek(k+t, k)* b^t * (1-b)^(k+1) * h(orbits{i}(end-k-t-1, :));
            end
            z{l_count}(i, k+1) = temp;
        end
    end
end

figure; tiledlayout(1, m, 'TileSpacing', 'Compact', 'Padding', 'tight'); 
legends = cell(1, length(l_range)); colors = lines(length(l_range)); 
for l_count = 1:length(l_range)
    l = l_range(l_count);
    legends{l_count} = ['$\ell = ', num2str(l), '$'];
end
for k = 0:m-1
    nexttile;
     for l_count = 1:length(l_range)
         l = l_range(l_count);
         hold on, plot(1:n, sort(z{l_count}(:, k+1), 'ascend'), color=colors(l_count, :));
     end
     legend(legends, 'interpreter', 'latex', 'Location', 'SouthEast'), xlabel('Sample', 'Interpreter', 'latex'), 
     ylabel(['$\tilde{z}_{', num2str(k), '}$'], 'Interpreter', 'latex');
end

%% 3. Approximate the inverse
z_KRR = z{3}; x_KRR = zeros(n, 3); 
for i = 1:n
    x_KRR(i, :) = orbits{i}(end, :);
end
% reg_KRR = 1e-3; width_z = 1.0; % two hyperparameters to tune
% grid search routine
reg_KRR_range = logspace(-4, -2, 5); 
width_z_range = logspace(-1, 2, 7); 
errors = zeros(length(reg_KRR_range), length(width_z_range));
for count1 = 1:length(reg_KRR_range)
    for count2 = 1:length(width_z_range)
        reg_KRR = reg_KRR_range(count1); width_z = width_z_range(count2);
        test1_cv;
        errors(count1, count2) = x_pred_error;
    end
end
figure; imagesc(log10(width_z_range), log10(reg_KRR_range), log10(errors)); 
colorbar; xlabel('$\log_{10}\sigma_z$', 'Interpreter', 'latex'), 
ylabel('$\log_{10}\alpha$', 'Interpreter', 'latex'); title('$\log_{10}\mathrm{MSE}$', 'Interpreter', 'latex'); 

[~, I] = min(errors, [], 'all'); 
reg_KRR_best = reg_KRR_range(mod(I, length(reg_KRR_range)));
width_z_best = width_z_range(ceil(I/length(reg_KRR_range))); width_z = width_z_best;
G_training = zeros(n, n); kernel_z = @(z1, z2) exp(-norm(z1-z2)^2/width_z^2);
for i1 = 1:n
    for i2 = 1:n
        G_training(i1, i2) = kernel_z(z_KRR(i1,:), z_KRR(i2,:));
    end
end
c_best = (G_training + reg_KRR_best*eye(n))\x_KRR;
save('test1.mat', 'x_KRR', 'z_KRR', 'reg_KRR_best', 'width_z_best', 'c_best')