a = 0.2; c = 0.25; b = 0.95;
z = [1; 0.5]; x = [1.25; 1.25]; % initialization
h = @(xx) 2*xx(1);
img = sqrt(-1);
vdm1 = (1-b)/(exp(img*c)-b); 
vdm2 = (1-b)/(exp(-img*c)-b);
vdm = [vdm1, vdm2; vdm1^2, vdm2^2];
zeta_dag = @(zz) real([1, 1; 1/img, -1/img]/2 * (vdm\zz));

A = [b, 0; 1-b, b]; B = [1-b; 0]; 

%% Simulate 
T = 150; 
z_rec = zeros(T+1, 2); z_rec(1, :) = z';
y_rec = zeros(T+1, 1); y_rec(1) = h(x);
x_rec = zeros(T+1, 2); x_rec(1, :) = x';
x_est_rec = zeros(T+1, 2); x_rec(1, :) = zeta_dag(z)';
for k = 1:T
    x_rec(k+1, :) = (forward(x_rec(k, :)'))';
    y_rec(k+1) = h(x_rec(k+1, :));
    z_rec(k+1, :) = (A * z_rec(k, :)' + B * y_rec(k))';
    x_est_rec(k+1, :) = (zeta_dag(z_rec(k+1, :)'))';
end

tiledlayout(2,1, 'TileSpacing', 'compact'); 
nexttile, plot(0:T, x_rec(:, 1), 'k', 0:T, x_est_rec(:, 1), 'r')
legend({'$x_1$', '$\hat{x}_1$'}, 'Interpreter', 'latex');
ylabel('$x_1$', 'Interpreter', 'latex'); 
nexttile, plot(0:T, x_rec(:, 2), 'k', 0:T, x_est_rec(:, 2), 'r');
legend({'$x_2$', '$\hat{x}_2$'}, 'Interpreter', 'latex');
xlabel('$t$', 'Interpreter', 'latex'), ylabel('$x_2$', 'Interpreter', 'latex'); 

function x_next = forward(x)
a = 0.2; c = 0.25; 
f_ct = @(x) [(1+a-a*norm(x)^2)*x(1)-c*x(2); 
    (1+a-a*norm(x)^2)*x(2)+c*x(1)];
sim = @(t,x) f_ct(x);
[~, sol] = ode45(sim, 0:0.05:1, x);
x_next = sol(end, :)';
end