addpath('C:\Users\wtang23\Dropbox\1 - Manuscripts\036Koopman-Automatica2025\Codes-SpecRKHS-Conradie\utils');

%% 1. Sampling
x = [5; 5; 5]; 
l = 52; n = 1000+l; m = 3; dt = 0.01;
orbit = Lorenz_simulate(x, dt, (300+n)*dt); 
figure; 
scatter3(orbit(end-1000:end, 1), orbit(end-1000:end, 2), orbit(end-1000:end, 3), 12, 'b');
xlabel('$x_1$', 'Interpreter', 'latex'), ylabel('$x_2$', 'Interpreter', 'latex'), 
zlabel('$x_3$', 'Interpreter', 'latex'), grid on; 

%% 2. Kernel interpolation for h(x)
x_KRR = orbit(end-n+1:end, :); 
width_x = 10; kernel_x = @(x1, x2) wendland(norm(x1-x2), width_x);
h = @(x) x(2); h_data = zeros(n, 1);
for i = 1:n
    h_data(i, :) = h(x_KRR(i, :)');
end
G_x = zeros(n, n);
for i1 = 1:n
    for i2 = 1:n
        G_x(i1, i2) = kernel_x(x_KRR(i1, :), x_KRR(i2, :));
    end
end
c_h = (G_x + 1e-5*eye(n)) \ h_data; 
h_pred = G_x*c_h; error_h = mean((h_data - h_pred).^2);
% make a plot to compare
[h_data_sorted, I] = sort(h_data, 'ascend'); h_pred_sorted = h_pred(I);
figure; scatter(h_data_sorted, h_pred_sorted, 12, 'b');
hold on, plot([h_data_sorted(1)-5, h_data_sorted(end)+5], [h_data_sorted(1)-5, h_data_sorted(end)+5], 'k');
xlabel('$h(x)$', 'Interpreter', 'latex'), ylabel('$\hat{h}(x)$', 'Interpreter', 'latex'); 

%% 3. Calculation of z
z_KRR = zeros(n, m); b = 0.9;
for k = 0:m-1
    pf = parfor_progress(n);
    pfcleanup = onCleanup(@() delete(pf));
    for j = 1:n
        temp = 0;
        for t = 0:l-m
            coef = nchoosek(k+t, k) * b^t * (1-b)^(k+1);
            temptemp = 0;
            for i = 1:n
                temptemp = temptemp + c_h(i)*kernel_x(x_KRR(i, :), orbit(end-n+j-k-t-1, :));
            end
            temp = temp + coef * temptemp;
        end
        z_KRR(j, k+1) = temp;
        parfor_progress(pf);
    end
end

%% 4. KRR for the observer
reg_KRR = 1e-4; width_z = 10; kernel_z = @(z1, z2) exp(-norm(z1-z2)^2/width_z^2);
G_z = zeros(n, n);
for i1 = 1:n
    for i2 = 1:n
        G_z(i1, i2) = kernel_z(z_KRR(i1,:), z_KRR(i2,:));
    end
end
c = (G_z + reg_KRR*eye(n))\x_KRR;
x_pred = G_z*c; x_pred_error = 1/n*norm(x_pred-x_KRR, 'F')^2; 
figure; tiledlayout(1, 3, 'TileSpacing', 'Compact', 'Padding', 'tight'); 
for k = 1:3
    nexttile(k); 
    xlabel(['$x_{', num2str(k), '}$'], 'Interpreter', 'latex'), 
    ylabel(['$\widehat{\zeta_{', num2str(k), '}^\dagger}(\tilde{\zeta})$'], 'Interpreter', 'latex'), 
    hold on, scatter(x_KRR(:, k), x_pred(:, k), 12);
    hold on, plot([min(x_KRR(:, k))-2.5, max(x_KRR(:, k))+2.5], [min(x_KRR(:, k))-2.5, max(x_KRR(:, k))+2.5], 'k'); 
end

save('test2.mat', 'x_KRR', 'z_KRR', 'reg_KRR', 'width_z', 'c')