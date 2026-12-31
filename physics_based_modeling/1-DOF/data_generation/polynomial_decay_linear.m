clc;
clear;
close;

starting_k = 1500;
stopping_k = 500;
step_size = 0.001;
test_length = 180;
m=1;
c=.2;
freq = 5;
n_tests = 100;

with_friction = true;
% friction element
F_brk = 0.05;
v_brk = 0.01;
F_c = 0.9*F_brk;

% constant ranges
D=[5,10];
E=[1,2];
M=[1,3];

%%
n_timesteps = floor(test_length/step_size);
t = linspace(0, test_length, n_timesteps)';
F = sin(2*pi*freq*t);
F_signal = [t, F];
%%
for i = 1:n_tests
    %%
    % produce k
    D_test=floor(rand()*(D(2)-D(1))+D(1));
    E_test=rand()*(E(2)-E(1))+E(1);
    M_test=rand()*(M(2)-M(1))+M(1);
    
    x_D=linspace(0,1,D_test+1);
    x_D([2,3,4,5]);
    y=1-x_D.^E_test*M_test;

    for point=1:length(y)
        if y(point)<0
            y(point)=0;
        end
    end

    y1=y(1);
    y2=y(2);
    y3=y(3);
    y4=y(4);

    y_interp = [1, y1, y2, y3, y4, 0];
    x_interp = [0, 0.2, 0.4, 0.6, 0.8, 1];
    y_interp = (starting_k-stopping_k)*y_interp+stopping_k;
    x_interp = x_interp*test_length;
    k = interp1(x_interp, y_interp, t);
    k_signal = [t, k];

    plot(t,k)
    hold on
    %%
    if with_friction
        out = sim('degrade_with_friction_v2.slx');
    else
        out = sim('degrade_no_friction_v2.slx');
    end
    save_data_out(out, i, with_friction);
    %%
end
function save_data_out(out, i, with_friction)
    x = out.displacement(:,2);
    v = out.velocity(:,2);
    a = out.acceleration(:,2);
    t = out.velocity(:,1);
    F = out.force(:,2);
    k = out.stiffness(:,2);
    if any(isnan(a))
        fprintf('nan values found.')
    end
    arr = [t, x, v, a, k, F];
    if with_friction
        writematrix(arr, "./data/polynomial_decay_linear_wf/test_"+i+".csv")
    else
        writematrix(arr, "./data/with_linear_decrease_nf/test_"+i+".csv");
    end
end